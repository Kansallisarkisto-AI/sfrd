import hashlib
import json
import uuid
from pathlib import Path
import shutil
import typing
#from typing import List
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from tqdm.auto import tqdm
from collections import defaultdict
import os
import numpy as np
import time
from sklearn.neighbors import NearestNeighbors

from .ioutils import read_image_cv

from .feats import SIFTMatcher, SIFTFeatures, SIFTFeaturesCopy, affine_is_valid, \
                   estimate_affine_from_landmarks, fullscale_bsplinegrid_from_landmarks, \
                   fullscale_thinplatespline_from_landmarks

from .graph import propagate_transforms_multi_source_dijkstra_numba
from .graph import build_track_components, build_tracks_and_canonical, canonical_landmarks
from .transforms import lift_affine_to_fullres
from .annotations_yolo import transform_yolo_obb_to_pages
from .page_similarity import phash
from .config import config

import cv2

from numba import types
from numba.typed import List

# Ensure process forking (important for CoW)
import multiprocessing as mp
from multiprocessing import Pool
import psutil
import gc

from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
#from mpire import WorkerPool
try:
    mp.set_start_method("fork")
except RuntimeError:
    pass

mat_type = types.float64[:, ::1]

edge_tuple_type = types.Tuple((
    types.int64,   # i
    types.int64,   # j
    mat_type,      # M_ij
    types.int64,   # dummy / weight placeholder if needed
    types.int64,    # alternative weight (inlier count)
    types.float64    # new weight (inlier ratio)
))


def build_edges_typed(edges_py):
    """Converts Python edge tuples into Numba-compatible typed edge tuples.

    Args:
        edges_py: Iterable of Python edge tuples containing affine transforms
            and matching metadata.

    Returns:
        numba.typed.List: Typed edge list compatible with Numba-compiled graph
        propagation functions.
    """
    edges_nb = List.empty_list(edge_tuple_type)

    for i, j, M_ij, inlier_pairs, w, inlier_ratio in edges_py:
        # critical: force contiguous memory instead of view
        M_clean = np.ascontiguousarray(M_ij.copy())

        edges_nb.append((
            np.int64(i),
            np.int64(j),
            M_clean,
            np.int64(0),     # placeholder instead of inlier_pairs
            np.int64(w),
            np.float64(inlier_ratio)
        ))

    return edges_nb


# Worker module-level variables, initialized by _init_worker()
_worker_matcher = None
_worker_ransac_thresh = None

'''
Global variables used for copy-on-write data sharing
between controller and worker processes. This is 
necessary, because it is the only efficient and easy way to distribute
such complex data structures among child processes 
(multiprocessing shared memory is too limited).
Copy-on-write only works on platforms with process forking, such as Linux!
'''
_worker_feats = None
_worker_shapes = None


def _init_worker(matcher_params, ransac_thresh):
    """
    Initialize worker processes (for ProcessPoolExecutor)

    Args:
        matcher_params: Parameters used to construct a SIFTMatcher instance.
        ransac_thresh: RANSAC reprojection threshold used during matching.
    """
    global _worker_matcher, _worker_ransac_thresh

    _worker_matcher = SIFTMatcher(**matcher_params)
    # _worker_matcher_cheap = SIFTMatcher(**matcher_cheap_params)
    _worker_ransac_thresh = ransac_thresh


def _reduce_feats(feats, k):
    """
    Selects only the k features with the highest "response", which
    is also used by OpenCV internally to rank features.
    For SIFT, this uses the built-in measure of contrast.
    Result should be roughly the same as lowering the nfeatures argument given to cv2.SIFT_create().
    Currently unused and unmaintained!

    Args:
        feats: SIFTFeatures object containing keypoints and descriptors.
        k: Number of strongest features to retain.

    Returns:
        SIFTFeaturesCopy: Reduced feature set containing only the top-k
        responses.
    """
    if feats.descriptors is None:
        return feats

    responses = np.array([kp[3] for kp in feats.keypoints])  # kp[3] = response
    idx = np.argsort(-responses)[:k]

    return SIFTFeaturesCopy(
        [feats.keypoints[i] for i in idx],
        feats.descriptors[idx]
    )


def bit_similarity(a, b):
    """Computes Hamming similarity between integers using XOR bit differences.

    Args:
        a: First integer hash value.
        b: Second integer hash value.

    Returns:
        int: Number of differing bits.
    """
    return (a ^ b).bit_count()


def _compute_edge_worker(args):
    """
    Align two pages
    Returns: affine transformation matrix, inlier pairs and their count

    Args:
        args: Tuple containing two page indices.

    Returns:
        tuple | None:
            Edge tuple containing page indices, affine transform,
            inlier correspondences, inlier count, and inlier ratio.

        Returns None if alignment fails or the affine transform is invalid.
    """
    global _worker_feats, _worker_shapes, _worker_ransac_thresh
    i, j = args

    fi_full = _worker_feats[i]
    fj_full = _worker_feats[j]
    shape_i = _worker_shapes[i]

    M_ij, inlier_pairs, inlier_ratio = _worker_matcher.match_ransac_affine(
        fi_full[0],
        fj_full[0],
        ransac_reproj_threshold=_worker_ransac_thresh,
        max_iters=config["ransac_graph"]["max_iters"],
        confidence=config["ransac_graph"]["confidence"]
    )

    if M_ij is None or not inlier_pairs or not affine_is_valid(M_ij, shape_i):
        return None
    
    inlier_pairs = np.asarray(inlier_pairs, dtype=np.int32)

    return (i, j, M_ij, inlier_pairs, int(inlier_pairs.shape[0]), inlier_ratio)

class NeighborPairs:
    """Iterator over candidate image pairs excluding root-root pairs."""

    def __init__(self, n, n_roots):
        """Initializes the pair iterator.

        Args:
            n: Total number of images.
            n_roots: Number of root/reference images.
        """
        self.n = n
        self.n_roots = n_roots

    def __iter__(self):
        """Iterates over valid image index pairs.

        Yields:
            tuple[int, int]: Pair of image indices.
        """
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if not (i < self.n_roots and j < self.n_roots):  # disallow pairs between two roots
                    yield (i, j)

    def __len__(self):
        """Returns the number of valid non-root image pairs that will be output by this iterator.

        Returns:
            int: Total number of candidate pairs.
        """
        total = self.n * (self.n - 1) // 2
        excluded = self.n_roots * (self.n_roots - 1) // 2
        return total - excluded

def make_gray_thumbnail(path, size):
    """
    Make grayscale (0...1) thumbnail from image
    """
    img = read_image_cv(path, max_dim=size)

    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img = cv2.resize(
        img,
        (size, size),
        interpolation=cv2.INTER_AREA
    )

    img = img.astype(np.float32) / 255.0

    return img

def _feature_cache_file(cache_dir, path, max_dim):
    """
    Cache file of the features of one image: keyed by the real path (so links share the cache), its size and
    modification time, and every setting that changes the features (max_dim, SIFT and prefilter descriptor config).
    """
    real = os.path.realpath(str(path))
    st = os.stat(real)
    sift, pre = config["sift"], config["prefiltering"]
    key = json.dumps([real, st.st_size, st.st_mtime_ns, max_dim, sift["nfeatures"], sift["contrast_threshold"],
                      sift["edge_threshold"], sift["sigma"], pre["descriptor"],
                      pre["pca_image_size"] if pre["descriptor"] == "pca" else pre["phash_bytes"]])
    return Path(cache_dir) / f"{hashlib.sha1(key.encode()).hexdigest()}.npz"


def _save_features(cache_file, sift_feats, shape, scale, descriptor):
    """
    Lossless compact copy of the features: OpenCV SIFT descriptors are integers 0..255 (stored as uint8), keypoint
    values are float32/int32 in OpenCV, the PCA thumbnail is uint8 / 255 and the pHash is bits.
    """
    keypoints = np.array([(kp[0][0], kp[0][1], kp[1], kp[2], kp[3]) for kp in sift_feats.keypoints],
                         dtype=np.float32).reshape(-1, 5)
    keypoint_ints = np.array([(kp[4], kp[5]) for kp in sift_feats.keypoints], dtype=np.int64).reshape(-1, 2)
    descriptors = sift_feats.descriptors
    has_descriptors = descriptors is not None
    if has_descriptors:
        descriptors_u8 = descriptors.astype(np.uint8)
        if not np.array_equal(descriptors_u8, descriptors):  # not integer valued (another detector): do not cache
            return
    else:
        descriptors_u8 = np.zeros((0, 128), np.uint8)
    if config["prefiltering"]["descriptor"] == "pca":
        descriptor_u8 = np.round(descriptor * 255.0).astype(np.uint8)
    else:
        descriptor_u8 = np.asarray(descriptor.hash, dtype=np.uint8)
    # unique temporary name: several threads or processes may write the same cache file at once
    tmp = cache_file.with_name(f"{cache_file.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp.npz")
    np.savez(tmp, keypoints=keypoints, keypoint_ints=keypoint_ints, descriptors=descriptors_u8,
             has_descriptors=has_descriptors, shape=np.array(shape), scale=np.array(scale, dtype=np.float64),
             descriptor=descriptor_u8)
    try:
        os.replace(tmp, cache_file)  # atomic, so that a concurrent reader never sees a partial file
    finally:
        if tmp.exists():
            tmp.unlink()


def _load_features(cache_file):
    """(SIFTFeaturesCopy, shape, scale, prefilter descriptor) as computed by build_edges_and_features_parallel"""
    import imagehash

    with np.load(cache_file) as data:
        kp, kp_int = data["keypoints"], data["keypoint_ints"]
        keypoints = [((float(a[0]), float(a[1])), float(a[2]), float(a[3]), float(a[4]), int(b[0]), int(b[1]))
                     for a, b in zip(kp, kp_int)]
        descriptors = data["descriptors"].astype(np.float32) if bool(data["has_descriptors"]) else None
        shape = tuple(int(v) for v in data["shape"])
        scale = data["scale"].item() if data["scale"].ndim == 0 else tuple(float(v) for v in data["scale"])
        if config["prefiltering"]["descriptor"] == "pca":
            descriptor = data["descriptor"].astype(np.float32) / 255.0
        else:
            descriptor = imagehash.ImageHash(data["descriptor"].astype(bool))
    return SIFTFeaturesCopy(keypoints, descriptors), shape, scale, descriptor


def build_edges_and_features_parallel(
    matcher_params: SIFTMatcher,
    images: typing.List[Path],
    max_dim: int | None,
    ransac_thresh: float,
    neighbor_pairs: NeighborPairs,
    max_workers: int | None = None,
    prefilter_k: int = 24,  # 24
    excluded_pairs: set | None = None,
    feature_cache_dir=None,
    edge_cache: dict | None = None
):
    """
    Extracts features and computes pairwise alignment edges in parallel.

    Pipeline stages:
        1. Parallel SIFT feature extraction.
        2. nearest-neighbor prefiltering with efficient tree search, either between PCA representations or between pHashes of the images.
        3. Parallel affine RANSAC matching.

    Args:
        matcher_params: Parameters used to initialize SIFTMatcher.
        images: List of image paths.
        max_dim: Maximum image dimension used during feature extraction (images are downscaled to this).
        ransac_thresh: RANSAC reprojection threshold.
        neighbor_pairs: Iterable of candidate image pairs.
        max_workers: Number of worker processes/threads.
        prefilter_k: Number of nearest neighbors retained per image.
        excluded_pairs: Optional set of (i, j) image index pairs (i < j) that are never aligned, e.g. a page and
            an identical copy of it among the roots. They do not count towards prefilter_k.
        feature_cache_dir: Optional directory where the features of every image are cached on disk (see
            _feature_cache_file()), so that repeated calls with the same images do not recompute them.
        edge_cache: Optional dict kept by the caller between calls: the pairwise RANSAC result of every pair of
            images (by real path, in the order of the call) is stored in it and reused instead of recomputed.
            Only valid between calls with the same configuration (features are deterministic).

    Returns:
        tuple:
            - list: Extracted feature data for each image.
            - list: Valid alignment edges between images.
    """
    # copy on write globals, necessary to save memory in multiprocessing
    global _worker_feats, _worker_shapes

    if max_workers is None:
        max_workers = psutil.cpu_count(logical=False)  # use physical cpu count instead of logical/hyperthreads

    matcher = SIFTMatcher(**matcher_params)

    # Stage 1: feature extraction (threads, opencv will release GIL)
    if feature_cache_dir is not None:
        Path(feature_cache_dir).mkdir(parents=True, exist_ok=True)

    def compute_feat(p):
        cache_file = _feature_cache_file(feature_cache_dir, p, max_dim) if feature_cache_dir is not None else None
        if cache_file is not None and cache_file.exists():
            try:
                return _load_features(cache_file)
            except Exception:  # a broken cache file is recomputed
                pass
        img_small, scale = read_image_cv(p, max_dim=max_dim, return_scale=True)

        if config["prefiltering"]["descriptor"] == "pca":
            thumb = make_gray_thumbnail(p, config["prefiltering"]["pca_image_size"])
            descriptor = thumb.flatten()
        else: # use phash
            # phash length is quite influential, think of it in terms of a 2D matrix: sqrt(32*8)=16 bins per side
            descriptor = phash(p, config["prefiltering"]["phash_bytes"])
        ret = (SIFTFeatures(matcher, img_small),
               img_small.shape[:2], scale, descriptor)
        if cache_file is not None:
            _save_features(cache_file, *ret)
        return ret  # returns SIFTFeatures, shape, scale, phash_tuple

    # Features are computed once per real file: the same image may be given twice (e.g. a page and a link to it),
    # and two threads computing it at once would do the work twice. The images share the (read-only) result.
    first_of_real = {}
    for p in images:
        first_of_real.setdefault(os.path.realpath(str(p)), p)
    unique = list(first_of_real.values())
    print("Started feats")
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        unique_feats = list(tqdm(
            ex.map(compute_feat, unique),
            total=len(unique)
        ))
    feats_of_real = dict(zip(first_of_real, unique_feats))
    feats = [feats_of_real[os.path.realpath(str(p))] for p in images]
    print("Feats finished")

    shapes = [f[1] for f in feats]

    # Stage 2: prefilter
    print("Prefiltering pairs...")
    # excluded partners (e.g. an identical copy, always the nearest neighbor) must not use up neighbor slots
    excluded_per_image = defaultdict(int)
    for a, b in excluded_pairs or ():
        excluded_per_image[a] += 1
        excluded_per_image[b] += 1
    n_neighbors = min(len(feats), prefilter_k + 1 + max(excluded_per_image.values(), default=0))

    if config["prefiltering"]["descriptor"] == "pca":
        print("Starting PCA")
        # build float matrix from raw downscaled grayscale images
        X = np.stack([
            f[3]
            for f in feats
        ])

        n_components = min(len(X)//2, config["prefiltering"]["pca_components"])
        pca = PCA(
            n_components=n_components,
            whiten=True,
            svd_solver="randomized",
            random_state=42
        )

        X = pca.fit_transform(X)
        X = normalize(X)
        # Nearest neighbor search on PCA representations of thumbnail images
        nn = NearestNeighbors(
            n_neighbors=n_neighbors,   # +1 because self-match included, + excluded partners
            metric="euclidean",
            algorithm="ball_tree",
            n_jobs=max_workers
        )

        # rebuild features with new PCA descriptor
        feats = [
            (f[0], f[1], f[2], X[i].astype(np.float32))
            for i, f in enumerate(feats)
        ]
    else:
        # Build binary matrix from phashes
        X = np.stack([
            f[3].hash.reshape(-1)
            for f in feats
        ])

        # Nearest neighbor search on phashes
        nn = NearestNeighbors(
            n_neighbors=n_neighbors,   # +1 because self-match included, + excluded partners
            metric="hamming",
            algorithm="ball_tree",
            n_jobs=max_workers
        )

    # store in globals (copy-on-write memory for forked processes)
    _worker_feats = feats
    _worker_shapes = shapes
    
    print("Nearest neighbors tree started")
    nn.fit(X)
    print("Nearest neighbors tree complete, starting search")
    start_time = time.time()

    _, indices = nn.kneighbors(X)
    end_time = time.time()
    print(f"Nearest neighbors search complete, time: {end_time - start_time}")

    filtered_pairs = set()

    for i in range(len(feats)):
        added = 0

        for j_idx in range(1, len(indices[i])):  # skip self
            j = indices[i][j_idx]

            # disallow root-root pairs
            if i < neighbor_pairs.n_roots and j < neighbor_pairs.n_roots:
                continue

            a, b = sorted((i, j))

            if excluded_pairs and (a, b) in excluded_pairs:
                continue

            filtered_pairs.add((a, b))
            added += 1

            if added >= prefilter_k:
                break

    filtered_pairs = list(filtered_pairs)
    del indices
    del X
    del nn

    print(f"Filtered {len(neighbor_pairs)} to {len(filtered_pairs)} pairs")

    edges = []

    # Pairs are identified by the real paths of their images (in the order of this call), so that a pair is matched
    # once even if an image appears twice (e.g. a page and a link to it), and results from earlier calls (edge_cache)
    # are reused. RANSAC runs once per unknown key, on the first pair with that key.
    real = [os.path.realpath(str(p)) for p in images]
    pairs_of_key = defaultdict(list)
    for i, j in filtered_pairs:
        pairs_of_key[(real[i], real[j])].append((i, j))
    known = {key: edge_cache[key] for key in pairs_of_key if edge_cache is not None and key in edge_cache}
    todo = [pairs[0] for key, pairs in pairs_of_key.items() if key not in known]
    print(f"{len(filtered_pairs)} pairs: {len(todo)} to match, the rest are duplicates or from the edge cache")

    gc.collect()
    #gc.freeze()  # try to prevent gc from clobbering forked CoW memory

    # Stage 3: RANSAC
    results = dict(known)  # key -> (M, inlier pairs, inlier count, inlier ratio) or None
    if todo:
        with Pool(
            processes=max_workers,
            initializer=_init_worker,
            initargs=(matcher_params, ransac_thresh),
            #maxtasksperchild=1000,
        ) as pool:
            for (i, j), r in tqdm(
                zip(todo, pool.imap(_compute_edge_worker, todo, chunksize=16)),
                total=len(todo),
            ):
                results[(real[i], real[j])] = None if r is None else r[2:]
        if edge_cache is not None:
            edge_cache.update({key: results[key] for key in results if key not in known})

    for key, pairs in pairs_of_key.items():
        if results[key] is not None:
            edges.extend((i, j) + results[key] for i, j in pairs)

    print("Finished build_edges_and_features_parallel")

    return feats, edges


def mean_transform_diff(T1, T2):
    """
    Computes mean absolute difference between shared transforms.

    Args:
        T1: Mapping from node ID to affine transform.
        T2: Mapping from node ID to affine transform.

    Returns:
        float: Mean absolute element-wise transform difference.
    """
    keys = set(T1.keys()) & set(T2.keys())

    total = 0.0
    count = 0

    for k in keys:
        diff = T1[k] - T2[k]
        total += np.abs(diff).mean()
        count += 1

    return total / count if count > 0 else 0.0


def mean_relative_transform_error(T1, T2, eps=1e-12):
    """
    Computes mean relative error between shared transforms.

    Args:
        T1: Mapping from node ID to affine transform.
        T2: Mapping from node ID to affine transform.
        eps: Small constant preventing division by zero.

    Returns:
        float: Mean relative transform error.
    """
    keys = set(T1.keys()) & set(T2.keys())

    total = 0.0
    count = 0

    for k in keys:
        A = T1[k]
        B = T2[k]

        num = np.linalg.norm(A - B)          # difference
        den = np.linalg.norm(B) + eps        # scale

        total += num / den
        count += 1

    return total / count if count > 0 else 0.0

# alignment globals, necessary for CoW multiprocessing
_final_all_images = None
_final_feats = None
_final_kpnode_to_lm = None
_final_lm_canon = None
_final_T_to_root = None
_final_root_ph = None
_final_root_index = None
_final_s_root_small = None
_final_n_roots = None
_final_ransac_threshold = None
_final_lm_canons = None  # final_alignment_all_roots(): root index -> lm_canon
_final_T_to_roots = None  # final_alignment_all_roots(): root index -> T_to_root
_final_min_matches = None
_final_min_inlier_ratio = None
_final_graph_fallback = None
_final_graph_fallback_min_inlier_ratio = None
_final_path_min_ratios = None  # page index -> smallest pairwise inlier ratio on its path to the owner root

def _align_worker(page_idx):
    """
    Worker function for parallel final alignment.

    Args:
        page_idx: Index of the page to align.

    Returns:
        tuple | None:
            Page index and alignment result tuple.

        Returns None if alignment fails.
    """
    global _final_all_images, _final_feats, _final_kpnode_to_lm, _final_lm_canon
    global _final_T_to_root, _final_root_ph, _final_root_index, _final_s_root_small
    global _final_n_roots, _final_ransac_threshold, _final_min_matches, _final_min_inlier_ratio
    global _final_graph_fallback, _final_graph_fallback_min_inlier_ratio, _final_path_min_ratios

    if page_idx < _final_n_roots:
        return None

    page = _final_all_images[page_idx]
    s_mov_small = _final_feats[page_idx][2]
    page_ph = _final_feats[page_idx][3]

    if config["prefiltering"]["descriptor"] == "pca":
        similarity_to_root = np.linalg.norm(
            page_ph - _final_root_ph
        )
    else:  # use phash
        similarity_to_root = page_ph - _final_root_ph

    fi = _final_feats[page_idx][0]
    page_shape = _final_feats[page_idx][1]

    estimation_result = estimate_affine_from_landmarks(
        page_idx,
        fi,
        _final_kpnode_to_lm,
        _final_lm_canon,
        ransac_thresh=_final_ransac_threshold,
        min_matches=_final_min_matches,
        max_iters=config["ransac_final"]["max_iters"],
        confidence=config["ransac_final"]["confidence"],
    )

    # proportional threshold: at least min_inlier_ratio of the root's landmarks (stable features) must be inliers,
    # in addition to min_matches. A rejected page is not aligned at all (no fallback to the graph transform), so that
    # pages sharing only e.g. headers or footers with the root are not aligned to it.
    if estimation_result is not None and _final_min_inlier_ratio:
        if estimation_result[1] < _final_min_inlier_ratio * len(_final_lm_canon):
            return None

    if estimation_result is None:
        # fallback to the transform propagated through the pairwise graph, without landmark inliers
        if not _final_graph_fallback:
            return None
        M_small = _final_T_to_root.get(page_idx)

        if M_small is None:
            return None

        # inlier ratio gate: every pairwise alignment on the chain to the root must have at least this inlier ratio
        # (pages linked to the root only through a weak edge, e.g. a shared header or stamp, are left unaligned)
        if _final_graph_fallback_min_inlier_ratio:
            path_ratio = (_final_path_min_ratios or {}).get(page_idx, 0.0)
            if path_ratio < _final_graph_fallback_min_inlier_ratio:
                return None

        M_full = lift_affine_to_fullres(
            M_small,
            s_mov=s_mov_small,
            s_ref=_final_s_root_small,
        )

        if config["thinplate"]["enabled"]:
            post_transform = {"tps": None, "page_shape": (0,0)}
        elif config["bspline"]["enabled"]:
            post_transform = None
        else:
            post_transform = None
        

        return page_idx, (
            _final_root_index,
            M_full,
            0,
            page,
            similarity_to_root,
            post_transform  # no thinplate or bspline
        )

    M_small, inlier_count, mean_residual = estimation_result

    M_full = lift_affine_to_fullres(
        M_small,
        s_mov=s_mov_small,
        s_ref=_final_s_root_small,
    )

    if config["thinplate"]["enabled"]:
        post_transform = fullscale_thinplatespline_from_landmarks(page, page_idx, M_full,
                                        page_shape, s_mov_small, _final_s_root_small,
                                        fi, _final_kpnode_to_lm, _final_lm_canon, 
                                        regularization_parameter=config["thinplate"]["regularization_parameter"])
    elif config["bspline"]["enabled"]:
        post_transform = fullscale_bsplinegrid_from_landmarks(page, page_idx, M_full,
                                                s_mov_small, _final_s_root_small,
                                                fi, _final_kpnode_to_lm, _final_lm_canon)
    else:
        post_transform = None

    return page_idx, (
        _final_root_index,
        M_full,
        inlier_count,
        page,
        mean_residual,
        post_transform
    )


def final_alignment_parallel(
    all_images,
    feats,
    n_roots,
    root_index,
    kpnode_to_lm,
    lm_canon,
    T_to_root,
    min_matches=10,
    ransac_threshold=3.0,
    processes=None,
    min_inlier_ratio=0.0,
    graph_fallback=True,
    graph_fallback_min_inlier_ratio=0.0,
    path_min_ratios=None,
):
    """
    Runs landmark-based final alignment in parallel.

    Args:
        all_images: List of all image paths.
        feats: Extracted feature data.
        n_roots: Number of root/reference images.
        root_index: Root image index.
        kpnode_to_lm: Mapping from keypoints to landmark IDs.
        lm_canon: Canonical landmark coordinates.
        T_to_root: Mapping from image index to root transform.
        min_matches: Minimum landmark matches required.
        ransac_threshold: RANSAC reprojection threshold.
        min_inlier_ratio: Minimum fraction of the root's landmarks that must be RANSAC inliers.
        graph_fallback: If landmark-based estimation fails, use the transform to root from the pairwise graph.
        graph_fallback_min_inlier_ratio: Inlier ratio gate of the fallback: the smallest pairwise inlier ratio on
            the page's path to the root must be at least this (0 disables the gate).
        path_min_ratios: Mapping from page index to the smallest pairwise inlier ratio on its path to its owner
            root (from propagate_transforms_multi_source_dijkstra_numba()), needed by the gate.
        processes: Number of worker processes.

    Returns:
        dict: Mapping from page index to alignment result tuple.
    """
    global _final_all_images, _final_feats, _final_kpnode_to_lm, _final_lm_canon
    global _final_T_to_root, _final_root_ph, _final_root_index, _final_s_root_small
    global _final_n_roots, _final_ransac_threshold, _final_min_matches, _final_min_inlier_ratio
    global _final_graph_fallback, _final_graph_fallback_min_inlier_ratio, _final_path_min_ratios

    _final_all_images = all_images
    _final_feats = feats
    _final_kpnode_to_lm = kpnode_to_lm
    _final_lm_canon = lm_canon
    _final_T_to_root = T_to_root
    _final_root_ph = feats[root_index][3]
    _final_root_index = root_index
    _final_s_root_small = feats[root_index][2]
    _final_n_roots = n_roots
    _final_ransac_threshold = ransac_threshold
    _final_min_matches = min_matches
    _final_min_inlier_ratio = min_inlier_ratio
    _final_graph_fallback = graph_fallback
    _final_graph_fallback_min_inlier_ratio = graph_fallback_min_inlier_ratio
    _final_path_min_ratios = path_min_ratios

    page_indices = range(n_roots, len(all_images))

    T_q = {}

    with Pool(processes or psutil.cpu_count(logical=False)) as pool:
        results = pool.imap_unordered(
            _align_worker,
            page_indices
        )

        for result in tqdm(results, total=len(all_images) - n_roots, desc="Final alignment"):
            if result is None:
                continue

            page_idx, value = result
            T_q[page_idx] = value

    return T_q

def _align_root_page_worker(task):
    """
    Worker of final_alignment_all_roots(): final alignment of one page to one root, as _align_worker() does for the
    root of final_alignment_parallel(). Returns (root index, _align_worker() result).
    """
    global _final_lm_canon, _final_T_to_root, _final_root_ph, _final_root_index, _final_s_root_small

    root_index, page_idx = task
    _final_lm_canon = _final_lm_canons[root_index]
    _final_T_to_root = _final_T_to_roots[root_index]
    _final_root_ph = _final_feats[root_index][3]
    _final_root_index = root_index
    _final_s_root_small = _final_feats[root_index][2]
    return root_index, _align_worker(page_idx)


def final_alignment_all_roots(
    all_images,
    feats,
    n_roots,
    tasks,
    kpnode_to_lm,
    lm_canons,
    T_to_roots,
    min_matches=10,
    ransac_threshold=3.0,
    processes=None,
    min_inlier_ratio=0.0,
    graph_fallback=True,
    graph_fallback_min_inlier_ratio=0.0,
    path_min_ratios=None,
):
    """
    final_alignment_parallel() for several roots in one process pool.

    Args:
        tasks: (root index, page index) pairs to align.
        kpnode_to_lm: Mapping from keypoints to landmark IDs, shared by the roots (see build_track_components()).
        lm_canons: Mapping from root index to that root's canonical landmark coordinates.
        T_to_roots: Mapping from root index to that root's mapping from image index to root transform.
        Others as in final_alignment_parallel() (graph_fallback_min_inlier_ratio, path_min_ratios too).

    Returns:
        dict: Mapping from root index to {page index: alignment result tuple}, for every root of lm_canons.
    """
    global _final_all_images, _final_feats, _final_kpnode_to_lm, _final_lm_canons, _final_T_to_roots
    global _final_n_roots, _final_ransac_threshold, _final_min_matches, _final_min_inlier_ratio
    global _final_graph_fallback, _final_graph_fallback_min_inlier_ratio, _final_path_min_ratios

    _final_all_images = all_images
    _final_feats = feats
    _final_kpnode_to_lm = kpnode_to_lm
    _final_lm_canons = lm_canons
    _final_T_to_roots = T_to_roots
    _final_n_roots = n_roots
    _final_ransac_threshold = ransac_threshold
    _final_min_matches = min_matches
    _final_min_inlier_ratio = min_inlier_ratio
    _final_graph_fallback = graph_fallback
    _final_graph_fallback_min_inlier_ratio = graph_fallback_min_inlier_ratio
    _final_path_min_ratios = path_min_ratios

    T_q = {root_index: {} for root_index in lm_canons}
    if not tasks:
        return T_q

    with Pool(processes or psutil.cpu_count(logical=False)) as pool:
        results = pool.imap_unordered(_align_root_page_worker, tasks, chunksize=4)
        for root_index, result in tqdm(results, total=len(tasks), desc="Final alignment"):
            if result is None:
                continue
            page_idx, value = result
            T_q[root_index][page_idx] = value

    return T_q


# ENTRY POINT
def align_pages(
    images_to_align: typing.List[Path],
    roots: typing.List[Path],
    yolo_obb_dir=None,
    excluded_pairs=None,
    return_edges=False,
    feature_cache_dir=None,
    edge_cache=None,
    return_landmarks=False
):
    """
    Aligns pages into one or more root/template coordinate systems.

    The pipeline:
        1. Extracts SIFT features.
        2. Builds pairwise alignment edges.
        3. Propagates transforms from all roots, competitively selecting the best chain of transformations to reach every node possible.
        4. Builds landmark tracks.
        5. Performs final landmark-based alignment refinement.

    Args:
        images_to_align: Pages requiring alignment.
        roots: Root/reference page images.
        yolo_obb_dir: YOLO OBB annotation directory (only used for debug output).
        excluded_pairs: Optional iterable of (path_a, path_b) pairs of images that must not be aligned with each
            other directly, e.g. a training page given as an image to align and the same page as a root (so that
            the page is aligned to the other roots instead of trivially to itself). Paths are compared as strings.
        return_edges: Also return the edges of the pairwise alignment graph (the same graph as the connected
            components of suggest_templates()).
        feature_cache_dir: Optional directory of cached image features, shared between calls and runs.
        edge_cache: Optional dict of pairwise RANSAC results, kept by the caller between calls with the same
            configuration (see build_edges_and_features_parallel()).
        return_landmarks: Also return the stable visual features of every root: its landmarks (keypoint tracks with
            at least min_support observations from pages chained to the root, see canonical_landmarks()) at their
            canonical positions in the root frame.

    Returns:
        tuple:
            - dict: Final alignment results indexed by image path.
            - list: Unaligned image paths.
            - list: Only with return_edges: (path_a, path_b, inlier count) of every pairwise alignment.
            - dict: Only with return_landmarks: {root path: (n, 2) float64 array of the landmarks' x, y relative to
              the root image size (0..1)}.
        None if no pair of images could be aligned.
    """
    all_images = roots + images_to_align
    n = len(all_images)
    n_roots = len(roots)

    excluded_index_pairs = None
    if excluded_pairs:
        index_of = {}
        for idx, path in enumerate(all_images):
            index_of.setdefault(str(path), []).append(idx)
        excluded_index_pairs = set()
        for path_a, path_b in excluded_pairs:
            for i in index_of.get(str(path_a), []):
                for j in index_of.get(str(path_b), []):
                    if i != j:
                        excluded_index_pairs.add((min(i, j), max(i, j)))

    neighbor_pairs = NeighborPairs(n, n_roots)

    feats, edges = build_edges_and_features_parallel(
        {"nfeatures": config["sift"]["nfeatures"], 
         "min_matches": config["ransac_graph"]["min_matches"],
         "lowes_ratio_threshold": config["sift"]["lowes_ratio_threshold"],
         "num_trees": config["flann"]["num_trees"]
        },
        all_images,
        config["page_alignment"]["max_alignment_dim"],
        config["ransac_graph"]["pixel_threshold"],
        neighbor_pairs,
        prefilter_k=config["prefiltering"]["k"],
        excluded_pairs=excluded_index_pairs,
        feature_cache_dir=feature_cache_dir,
        edge_cache=edge_cache
    )

    if not edges:
        return None

    root_indices = list(range(n_roots))
    root_indices_numba = List(root_indices)  # numba typed list

    edges_numba = build_edges_typed(edges)

    print("Starting dijkstra")
    # One global propagation: all roots compete simultaneously
    T_all, owner, dist, path_min_ratios = propagate_transforms_multi_source_dijkstra_numba(
        len(feats),
        root_indices_numba,  # _numba
        edges_numba,  # _numba
        hop_penalty=config["transform_propagation"]["hop_penalty"],
        prob_floor=1e-6,
        inlier_tau=float(config["transform_propagation"].get("inlier_tau", 0.0)),
    )

    graph_fallback = config["ransac_final"].get("graph_fallback", False)
    graph_fallback_min_inlier_ratio = float(config["ransac_final"].get("graph_fallback_min_inlier_ratio", 0.3))
    path_min_ratios = dict(path_min_ratios)  # plain dict for the worker processes

    # numba variants not needed after this
    del edges_numba
    del root_indices_numba

    T_q_list = []

    print("Starting to build tracks and canonical, final alignment")
    # The tracks (components of keypoints over all edges) are the same for every root, so they are built once; only
    # the landmarks (components with enough observations from the root's own pages) and their canonical positions
    # depend on the root. Same result as build_tracks_and_canonical(strict=False) for every root.
    kpnode_to_lm, components, image_components = build_track_components(edges)
    min_support = config["page_alignment"]["min_support"]
    min_matches = config["ransac_final"]["min_matches"]

    component_image_counts = {}  # component -> {image: number of its keypoints in the component}

    def image_counts(c):
        if c not in component_image_counts:
            counts = defaultdict(int)
            for i, _ in components[c]:
                counts[i] += 1
            component_image_counts[c] = counts
        return component_image_counts[c]

    lm_canons, T_to_roots, tasks = {}, {}, []
    for root_idx in root_indices:
        # Keep only nodes assigned to this root
        T_root = {node: T_all[node]
                  for node, r in owner.items() if r == root_idx}
        lm_canon = canonical_landmarks(feats, components, T_root, min_support=min_support,
                                       image_components=image_components)
        lm_canons[root_idx] = lm_canon
        T_to_roots[root_idx] = T_root

        # A page can only be aligned to this root if at least min_matches of its keypoints have a landmark of the
        # root (estimate_affine_from_landmarks()) or, failing that, if it has a transform to the root (fallback, if
        # enabled): the other pages would give None, so they are not sent to the workers.
        landmark_keypoints = defaultdict(int)
        for c in lm_canon:
            for i, count in image_counts(c).items():
                landmark_keypoints[i] += count
        tasks.extend((root_idx, page_idx) for page_idx in range(n_roots, len(all_images))
                     if landmark_keypoints[page_idx] >= min_matches or (graph_fallback and page_idx in T_root))

    print(f"Tracks complete, starting final alignment in parallel: {len(tasks)} page and root pairs "
          f"for {len(root_indices)} roots")

    final_per_root = final_alignment_all_roots(
        all_images,
        feats,
        n_roots,
        tasks,
        kpnode_to_lm,
        lm_canons,
        T_to_roots,
        min_matches=min_matches,
        ransac_threshold=config["ransac_final"]["pixel_threshold"],
        min_inlier_ratio=config["ransac_final"].get("min_inlier_ratio", 0.0),
        graph_fallback=graph_fallback,
        graph_fallback_min_inlier_ratio=graph_fallback_min_inlier_ratio,
        path_min_ratios=path_min_ratios,
    )
    T_q_list = [final_per_root[root_idx] for root_idx in root_indices]  # in root order, as the merge below expects

    if config["debug"]["enabled"]:
        for root_idx, final in zip(root_indices, T_q_list):
            with open(f'T_q_{os.path.basename(roots[root_idx]).split(".")[0]}.json', 'w') as fp:
                json.dump(final, fp, default=lambda o: 'not serialized')

    T_q = {}
    for d in T_q_list:
        for key, value in d.items():
            # replace if doesn't exist or new value has higher inlier count, or >= inlier count and lower mean residual
            if key not in T_q or value[2] > T_q[key][2] or (value[2] >= T_q[key][2] and value[4] < T_q[key][4]):
                T_q[key] = value

    if config["debug"]["enabled"]:
        with open('T_q_final.json', 'w') as fp:
            json.dump(T_q, fp, default=lambda o: 'not serialized')
        
        transform_yolo_obb_to_pages(
            yolo_obb_dir,   # contains images/, labels/, classes.txt
            T_q,
            all_images,
            output_dir="aligned"
        )

    if config["debug"]["enabled"]:
        Path("unaligned").mkdir(exist_ok=True)
    
    unaligned = []
    for pageidx in range(0, n):
        if pageidx >= n_roots and pageidx not in T_q:
            pagepath = all_images[pageidx]
            if config["debug"]["enabled"]:
                shutil.copy2(str(pagepath), str(
                    Path("unaligned") / Path(pagepath).name))
            
            unaligned.append(pagepath)

    pretty_output_dict = {}
    for id, value in T_q.items():
        root_index, transformation_to_root, inlier_count, page, mean_residual, bspline = value
        pretty_output_dict[all_images[id]] = {"root_path": all_images[root_index],
                                               "transformation_to_root": transformation_to_root,
                                               "post_transformation": bspline,
                                               "inlier_count": inlier_count, "mean_residual": mean_residual}
    out = (pretty_output_dict, unaligned)
    if return_edges:
        out += ([(all_images[i], all_images[j], int(w)) for i, j, _, _, w, _ in edges],)
    if return_landmarks:
        landmarks = {}
        for root_idx in root_indices:
            h_small, w_small = feats[root_idx][1][:2]  # lm_canon is in root thumbnail pixels
            points = np.array(list(lm_canons[root_idx].values()), dtype=np.float64).reshape(-1, 2)
            landmarks[all_images[root_idx]] = points / np.array([w_small, h_small], dtype=np.float64)
        out += (landmarks,)
    return out


# simple tests during development
if __name__ == "__main__":
    test_images = list(Path("tests/out").glob("*.jpg"))

    annotations_dir = "yolo-obb"
    roots = list((Path(annotations_dir) / Path("images")).glob("*.jpg"))

    # change config temporarily for testing purposes
    config["debug"]["enabled"] = True
    feats, edges, T_q, unaligned = align_pages(test_images, roots, annotations_dir)

    # print(T_q)

    print(len(edges))
