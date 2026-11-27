import json
import os
import sys
from datetime import datetime

import numpy as np
import torch
import torch.utils.data as tdata
from torchvision import transforms
from typing import Any, Dict, List, Optional, Tuple
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.errors import InterpolationKeyError
import ast

from lib.topo_utils import (
    HillshadeConfig,
    compute_dynamic_hillshade_sequence,
    compute_hillshade,
    ensure_size_hw,
    load_dem_patch,
    parse_hillshade_config,
    hillshade_geometry_signature,
    dem_grid_north_azimuth,
    dem_grid_location,
)


class PASTISDataset(tdata.Dataset):
    def __init__(
        self,
        root: str,
        split: str = 'train',
        channels: str = 'bgr-nir',
        filter_settings: Optional[Dict | DictConfig] = None,
        crop_settings: Optional[Dict | DictConfig] = None,
        pe_strategy: str = 'day-of-year',
        mask_kwargs: Optional[Dict | DictConfig] = None,
        augment: bool = False,
        max_seq_length: Optional[int] = None,
        rescale: bool = True,
        ifTestClip: bool = False,
        ifCTHW: bool = False,
        norm=True,
        target="semantic",
        cache=False,
        mem16=False,
        reference_date="2024-06-01",
        class_mapping=None,
        mono_date=None,
        sats=["S2"],
        date_rescale=False,
        hillshade: Optional[Dict | DictConfig] = None,
        folds=None,
        normalization_folds=None,
        min_valid_frames: int = 0,
        fixed_mask_dir=None,
    ):
        super(PASTISDataset, self).__init__()
        if filter_settings is None:
            filter_settings = {
                'type': 'cloud-free',
                'min_length': 10,
                'return_valid_obs_only': True,
                'max_t_sampling': None
            }
        self.filter_settings = filter_settings
        self.max_seq_length = max_seq_length
        self.rescale = rescale
        self.channels = channels
        self.root = root
        self.split = split
        self.mask_path = os.path.join(root, "REAL_MASKS")
        self.fixed_mask_dir = fixed_mask_dir
        self.norm = norm
        self.reference_date = datetime(*map(int, reference_date.split("-")))
        self.cache = cache
        self.mem16 = mem16
        self.mono_date = None
        if mono_date is not None:
            self.mono_date = (
                datetime(*map(int, mono_date.split("-")))
                if "-" in mono_date
                else int(mono_date)
            )
        self.memory = {}
        self.memory_dates = {}
        self.class_mapping = (
            np.vectorize(lambda x: class_mapping[x])
            if class_mapping is not None
            else class_mapping
        )
        self.target = target
        self.sats = sats
        self.date_rescale = date_rescale

        self.hillshade_cfg = self._parse_hillshade_config(hillshade)
        if self.hillshade_cfg.enabled:
            dem_dir = self.hillshade_cfg.dem_dir
            if isinstance(dem_dir, str):
                dem_dir_norm: Optional[str] = os.path.expandvars(os.path.expanduser(dem_dir))

                # Be defensive about unresolved OmegaConf interpolations when configs are passed around.
                if "${" in dem_dir_norm:
                    dem_dir_norm = (
                        dem_dir_norm.replace("${data.root}", self.root)
                        .replace("${root}", self.root)
                        .replace("${..root}", self.root)
                    )
                    if "${" in dem_dir_norm:
                        dem_dir_norm = None

                if dem_dir_norm is not None and not os.path.isabs(dem_dir_norm):
                    dem_dir_norm = os.path.join(self.root, dem_dir_norm)

                if dem_dir_norm != dem_dir:
                    self.hillshade_cfg = HillshadeConfig(**{**self.hillshade_cfg.__dict__, "dem_dir": dem_dir_norm})

            if self.hillshade_cfg.dem_dir is None:
                default_dem_dir = os.path.join(self.root, "DEM")
                if os.path.isdir(default_dem_dir):
                    self.hillshade_cfg = HillshadeConfig(**{**self.hillshade_cfg.__dict__, "dem_dir": default_dem_dir})

        # Image size
        self.crop_settings = crop_settings
        self.image_size = crop_settings.shape if self.crop_settings.enabled else (128, 128)

        if filter_settings and filter_settings.get('type', None) is not None:
            self.variable_seq_length = filter_settings.return_valid_obs_only
        else:
            self.variable_seq_length = False

        # Load metadata
        print("Reading patch metadata . . .")
        # Avoid requiring geopandas/shapely/pyproj at runtime: we only need properties from metadata.geojson.
        metadata_path = os.path.join(root, "metadata.geojson")
        with open(metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        feats = meta.get("features", [])
        meta_by_id: Dict[int, Dict[str, Any]] = {}
        patch_geometry: Dict[int, Any] = {}
        for feat in feats:
            props = feat.get("properties") or {}
            id_patch = props.get("ID_PATCH", feat.get("id"))
            if id_patch is None:
                continue
            try:
                id_patch_int = int(id_patch)
            except Exception:
                continue
            meta_by_id[id_patch_int] = props
            patch_geometry[id_patch_int] = feat.get("geometry")

        if folds is None:
            folds = [1, 2, 3, 4] if split == 'train' else ([5] if split == 'test' else None)
        else:
            folds = [int(f) for f in folds]
            if not folds or any(f not in range(1, 6) for f in folds):
                raise ValueError('folds must be a nonempty subset of 1..5')
        self.folds = folds
        self.normalization_folds = normalization_folds

        self.meta_patch = meta_by_id
        self.patch_geometry = patch_geometry
        self.id_patches = sorted(self.meta_patch.keys())
        if folds is not None:
            self.id_patches = [
                pid for pid in self.id_patches if int(self.meta_patch[pid].get("Fold", -1)) in folds
            ]
        self.len = len(self.id_patches)

        # Prepare date tables.
        # date_tables keeps a coarse indicator over date_range for backward compatibility.
        # date_sequences preserves the original per-frame sequence (including duplicate dates),
        # which is required to keep SAR frame/date alignment intact.
        self.date_tables = {s: {} for s in sats}
        self.date_sequences = {s: {} for s in sats}
        self.timestamp_sequences = {s: {} for s in sats}
        self.date_range = np.array(range(-200, 600))
        date0 = int(self.date_range[0])
        n_dates = int(self.date_range.shape[0])
        for s in sats:
            key = f"dates-{s}"
            for pid in self.id_patches:
                date_seq = self.meta_patch.get(pid, {}).get(key, {})
                if isinstance(date_seq, str):
                    try:
                        date_seq = json.loads(date_seq)
                    except Exception:
                        date_seq = ast.literal_eval(date_seq)

                # Keep original temporal sequence with duplicates.
                seq_days: List[int] = []
                if isinstance(date_seq, dict):
                    # Metadata uses {"0": yyyymmdd, "1": yyyymmdd, ...}; preserve order by numeric key.
                    try:
                        items = sorted(date_seq.items(), key=lambda kv: int(kv[0]))
                    except Exception:
                        items = list(date_seq.items())
                    seq_vals = [v for _, v in items]
                elif isinstance(date_seq, (list, tuple)):
                    seq_vals = list(date_seq)
                else:
                    seq_vals = []

                indicator = np.zeros((n_dates,), dtype=int)
                for x in seq_vals:
                    try:
                        x_int = int(x)
                    except Exception:
                        continue
                    sdate = str(x_int)
                    if len(sdate) < 8:
                        sdate = sdate.zfill(8)
                    try:
                        dt = datetime(int(sdate[:4]), int(sdate[4:6]), int(sdate[6:8]))
                    except Exception:
                        continue

                    day = (dt - self.reference_date).days
                    seq_days.append(int(day))
                    idx = int(day - date0)
                    if 0 <= idx < n_dates:
                        indicator[idx] = 1

                self.date_tables[s][pid] = indicator
                self.date_sequences[s][pid] = np.asarray(seq_days, dtype=np.int64)
                self.timestamp_sequences[s][pid] = list(seq_vals)
            continue
            dates = self.meta_patch["dates-{}".format(s)]
            date_table = pd.DataFrame(
                index=self.meta_patch.index, columns=self.date_range, dtype=int
            )
            for pid, date_seq in dates.items():
                # 🔧 修复：确保是 dict
                if isinstance(date_seq, str):
                    try:
                        date_seq = json.loads(date_seq)
                    except Exception:
                        date_seq = ast.literal_eval(date_seq)

                d = pd.DataFrame().from_dict(date_seq, orient="index")
                d = d[0].apply(
                    lambda x: (
                        datetime(int(str(x)[:4]), int(str(x)[4:6]), int(str(x)[6:]))
                        - self.reference_date
                    ).days
                )
                date_table.loc[pid, d.values] = 1
            date_table = date_table.fillna(0)
            self.date_tables[s] = {
                index: np.array(list(d.values()))
                for index, d in date_table.to_dict(orient="index").items()
            }

        print("Done.")

        # Fold filtering is already applied above when building self.id_patches / self.len.
        # ✅ 确保 len 初始化
        # self.len is already set above.
        # self.id_patches is already set above.

        # Normalisation values
        if norm:
            self.norms = {}
            for s in self.sats:
                if s != "S2":
                    with open(
                        os.path.join(root, "NORM_{}_patch.json".format(s)), "r"
                    ) as file:
                        normvals = json.loads(file.read())
                    selected_folds = normalization_folds if normalization_folds is not None else (folds if folds is not None else range(1, 6))
                    means = [normvals["Fold_{}".format(f)]["mean"] for f in selected_folds]
                    stds = [normvals["Fold_{}".format(f)]["std"] for f in selected_folds]
                    self.norms[s] = np.stack(means).mean(axis=0), np.stack(stds).mean(axis=0)
                    self.norms[s] = (
                        torch.from_numpy(self.norms[s][0]).float(),
                        torch.from_numpy(self.norms[s][1]).float(),
                    )
        else:
            self.norms = None

        # Bad frames
        with open(os.path.join(root, "bad_frames.json"), "r") as file:
            bad_frames = json.load(file)
        self.bad_frames = {int(k): v for k, v in bad_frames.items()}
        self.excluded_short_patches = []
        if min_valid_frames:
            if int(min_valid_frames) < 1:
                raise ValueError('min_valid_frames must be positive when enabled')
            for pid in self.id_patches:
                count = len(self.date_sequences.get('S2', {}).get(pid, []))
                if self.filter_settings.get('type') == 'cloud-free' and self.filter_settings.get('return_valid_obs_only', True):
                    count -= len({int(i) for i in self.bad_frames.get(pid, []) if 0 <= int(i) < count})
                if count < int(min_valid_frames):
                    self.excluded_short_patches.append(pid)
            self.id_patches = [pid for pid in self.id_patches if pid not in self.excluded_short_patches]
            self.len = len(self.id_patches)

        # Channels
        if 'bgr' == self.channels[:3]:
            self.num_channels = 3
            self.c_index_rgb = torch.Tensor([2, 1, 0]).long()
            self.s2_channels = [0, 1, 2]
        else:
            self.num_channels = 10
            self.c_index_rgb = torch.Tensor([2, 1, 0]).long()
            self.s2_channels = list(np.arange(10))

        if '-nir' in self.channels:
            self.num_channels += 1
            self.c_index_nir = torch.Tensor([3]).long()
            self.s2_channels += [6]
        elif 'all' in self.channels:
            self.c_index_nir = torch.Tensor([6]).long()
        else:
            self.c_index_nir = torch.from_numpy(np.array(np.nan))

        print("Dataset ready.")

    # ✅ 修复 __len__ 正确缩进
    def __len__(self):
        return self.len

    @staticmethod
    def _parse_hillshade_config(hillshade: Optional[Dict | DictConfig]) -> HillshadeConfig:
        if hillshade is None:
            return HillshadeConfig(enabled=False)
        if isinstance(hillshade, bool):
            return parse_hillshade_config(hillshade)

        if isinstance(hillshade, DictConfig):
            try:
                cfg = OmegaConf.to_container(hillshade, resolve=True)
            except InterpolationKeyError:
                cfg = OmegaConf.to_container(hillshade, resolve=False)
        else:
            cfg = dict(hillshade)

        cfg = {} if cfg is None else cfg
        if not isinstance(cfg, dict):
            return HillshadeConfig(enabled=bool(cfg))

        return parse_hillshade_config(cfg)

    def get_dates(self, id_patch, sat):
        seq = None
        if hasattr(self, "date_sequences"):
            seq = self.date_sequences.get(sat, {}).get(id_patch, None)
        if seq is not None and len(seq) > 0:
            return np.asarray(seq, dtype=np.int64)
        return self.date_range[np.where(self.date_tables[sat][id_patch] == 1)[0]]

    def get_timestamps(self, id_patch, sat) -> List[Any]:
        seq = None
        if hasattr(self, "timestamp_sequences"):
            seq = self.timestamp_sequences.get(sat, {}).get(id_patch, None)
        if seq is None:
            return []
        return list(seq)

    @staticmethod
    def _bounds_from_geojson_geometry(geom: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
        if not isinstance(geom, dict):
            return None

        gtype = geom.get("type")
        coords = geom.get("coordinates")
        if gtype not in {"Polygon", "MultiPolygon"} or coords is None:
            return None

        xs: List[float] = []
        ys: List[float] = []
        if gtype == "Polygon":
            polygons = [coords]
        else:
            polygons = coords

        for poly in polygons:
            for ring in poly:
                for x, y in ring:
                    xs.append(float(x))
                    ys.append(float(y))

        if not xs:
            return None
        return min(xs), min(ys), max(xs), max(ys)

    @staticmethod
    def _try_float(value: Any) -> Optional[float]:
        try:
            out = float(value)
        except Exception:
            return None
        if not np.isfinite(out):
            return None
        return out

    def _get_patch_latlon(self, id_patch: int) -> Tuple[float, float]:
        props = self.meta_patch.get(id_patch, {}) or {}

        latitude_keys = []
        longitude_keys = []
        if self.hillshade_cfg.latitude_field:
            latitude_keys.append(self.hillshade_cfg.latitude_field)
        if self.hillshade_cfg.longitude_field:
            longitude_keys.append(self.hillshade_cfg.longitude_field)

        latitude_keys.extend(["latitude", "lat", "LATITUDE", "LAT", "center_lat", "CENTROID_Y"])
        longitude_keys.extend(["longitude", "lon", "LONGITUDE", "LON", "center_lon", "CENTROID_X"])

        lat = next((val for k in latitude_keys if (val := self._try_float(props.get(k))) is not None), None)
        lon = next((val for k in longitude_keys if (val := self._try_float(props.get(k))) is not None), None)
        if lat is not None and lon is not None:
            return float(lat), float(lon)

        bounds = self._bounds_from_geojson_geometry(self.patch_geometry.get(id_patch))
        if bounds is not None:
            minx, miny, maxx, maxy = bounds
            lon = 0.5 * (minx + maxx)
            lat = 0.5 * (miny + maxy)
            if -180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0:
                return float(lat), float(lon)

        raise ValueError(
            f"Cannot resolve latitude/longitude for patch {id_patch}. "
            "Provide metadata lon/lat fields or keep metadata.geojson in lon/lat coordinates."
        )

    @staticmethod
    def _dedup_dates_keep_best_frame(data_tchw: torch.Tensor, dates_t: torch.Tensor, score_channels: int = 2):
        """
        For duplicate date stamps, keep the frame with the strongest spatial variability.
        This avoids selecting placeholder/flat SAR frames when duplicate acquisitions exist.
        """
        if data_tchw is None or dates_t is None:
            return data_tchw, dates_t
        if int(dates_t.numel()) <= 1:
            return data_tchw, dates_t

        by_day: Dict[int, List[int]] = {}
        order: List[int] = []
        for i, d in enumerate(dates_t.detach().cpu().tolist()):
            di = int(d)
            if di not in by_day:
                by_day[di] = []
                order.append(di)
            by_day[di].append(i)

        selected: List[int] = []
        cmax = int(min(max(score_channels, 1), int(data_tchw.shape[1])))
        for d in order:
            idxs = by_day[d]
            if len(idxs) == 1:
                selected.append(idxs[0])
                continue
            best_i = idxs[0]
            best_score = -1.0
            for j in idxs:
                f = data_tchw[j, :cmax]
                score = float(f.std().item())
                if score > best_score:
                    best_score = score
                    best_i = j
            selected.append(best_i)

        if len(selected) == len(dates_t):
            return data_tchw, dates_t

        sel = torch.as_tensor(selected, dtype=torch.long)
        return data_tchw[sel], dates_t[sel]

    def __getitem__(self, item):
        id_patch = self.id_patches[item]

        # Retrieve and prepare satellite data
        if not self.cache or item not in self.memory.keys():
            data = {
                satellite: np.load(
                    os.path.join(
                        self.root,
                        "DATA_{}".format(satellite),
                        "{}_{}.npy".format(satellite, id_patch),
                    )
                ).astype(np.float32)
                for satellite in self.sats
            }  # T x C x H x W arrays

            data = {s: torch.from_numpy(a) for s, a in data.items()}


            if self.norm:
                for s, d in data.items():
                    if s == "S2":
                        data[s] = torch.clamp(d, 0, 8000) / 8000
                    else:
                        mid = (d - self.norms[s][0][None, :, None, None]) / self.norms[s][1][None, :, None, None]
                        data[s] = torch.clamp(mid, -2, 2) / 2 # SAR data is rescale to [-1, 1]


            if self.target == "semantic":
                target = np.load(
                    os.path.join(
                        self.root, "ANNOTATIONS", "TARGET_{}.npy".format(id_patch)
                    )
                )
                target = torch.from_numpy(target[0].astype(int))

                if self.class_mapping is not None:
                    target = self.class_mapping(target)

            elif self.target == "instance":
                heatmap = np.load(
                    os.path.join(
                        self.root,
                        "INSTANCE_ANNOTATIONS",
                        "HEATMAP_{}.npy".format(id_patch),
                    )
                )

                instance_ids = np.load(
                    os.path.join(
                        self.root,
                        "INSTANCE_ANNOTATIONS",
                        "INSTANCES_{}.npy".format(id_patch),
                    )
                )
                pixel_to_object_mapping = np.load(
                    os.path.join(
                        self.root,
                        "INSTANCE_ANNOTATIONS",
                        "ZONES_{}.npy".format(id_patch),
                    )
                )

                pixel_semantic_annotation = np.load(
                    os.path.join(
                        self.root, "ANNOTATIONS", "TARGET_{}.npy".format(id_patch)
                    )
                )

                if self.class_mapping is not None:
                    pixel_semantic_annotation = self.class_mapping(
                        pixel_semantic_annotation[0]
                    )
                else:
                    pixel_semantic_annotation = pixel_semantic_annotation[0]

                size = np.zeros((*instance_ids.shape, 2))
                object_semantic_annotation = np.zeros(instance_ids.shape)
                for instance_id in np.unique(instance_ids):
                    if instance_id != 0:
                        h = (instance_ids == instance_id).any(axis=-1).sum()
                        w = (instance_ids == instance_id).any(axis=-2).sum()
                        size[pixel_to_object_mapping == instance_id] = (h, w)
                        object_semantic_annotation[
                            pixel_to_object_mapping == instance_id
                        ] = pixel_semantic_annotation[instance_ids == instance_id][0]

                target = torch.from_numpy(
                    np.concatenate(
                        [
                            heatmap[:, :, None],  # 0
                            instance_ids[:, :, None],  # 1
                            pixel_to_object_mapping[:, :, None],  # 2
                            size,  # 3-4
                            object_semantic_annotation[:, :, None],  # 5
                            pixel_semantic_annotation[:, :, None],  # 6
                        ],
                        axis=-1,
                    )
                ).float()

            if self.cache:
                if self.mem16:
                    self.memory[item] = [{k: v.half() for k, v in data.items()}, target]
                else:
                    self.memory[item] = [data, target]

        else:
            data, target = self.memory[item]
            if self.mem16:
                data = {k: v.float() for k, v in data.items()}

        # Retrieve date sequences
        if not self.cache or id_patch not in self.memory_dates.keys():
            dates = {
                s: torch.from_numpy(self.get_dates(id_patch, s)) for s in self.sats
            }
            if self.cache:
                self.memory_dates[id_patch] = dates
        else:
            dates = {k: v.clone() for k, v in self.memory_dates[id_patch].items()}

        timestamps_s2 = self.get_timestamps(id_patch, "S2") if "S2" in self.sats else None

        # Align per-satellite frame count and date count.
        # In some custom datasets, repeated calendar dates may be collapsed in date tables,
        # while image stacks still keep all frames. Keep both sides consistent to avoid
        # index overflow in downstream temporal sampling.
        for sat in self.sats:
            if sat not in data or sat not in dates or dates[sat] is None:
                continue
            n_data = int(data[sat].shape[0])
            n_dates = int(dates[sat].shape[0])
            if n_data <= 0 or n_dates <= 0:
                raise RuntimeError(f"Empty sequence for {sat} at patch {id_patch}: data={n_data}, dates={n_dates}")
            if n_data == n_dates:
                continue

            n_target = min(n_data, n_dates)
            if n_data != n_target:
                idx_data = torch.linspace(0, n_data - 1, steps=n_target).round().long()
                idx_data = torch.clamp(idx_data, min=0, max=n_data - 1)
                data[sat] = data[sat][idx_data, ...]
            if n_dates != n_target:
                idx_dates = torch.linspace(0, n_dates - 1, steps=n_target).round().long()
                idx_dates = torch.clamp(idx_dates, min=0, max=n_dates - 1)
                dates[sat] = dates[sat][idx_dates]
                if sat == "S2" and timestamps_s2 is not None:
                    timestamps_s2 = [timestamps_s2[int(i)] for i in idx_dates.tolist()]

        if self.mono_date is not None:
            if isinstance(self.mono_date, int):
                data = {s: data[s][self.mono_date].unsqueeze(0) for s in self.sats}
                dates = {s: dates[s][self.mono_date] for s in self.sats}
                if timestamps_s2 is not None:
                    timestamps_s2 = [timestamps_s2[int(self.mono_date)]]
            else:
                mono_delta = (self.mono_date - self.reference_date).days
                mono_date = {
                    s: int((dates[s] - mono_delta).abs().argmin()) for s in self.sats
                }
                data = {s: data[s][mono_date[s]].unsqueeze(0) for s in self.sats}
                dates = {s: dates[s][mono_date[s]] for s in self.sats}
                if timestamps_s2 is not None and "S2" in mono_date:
                    timestamps_s2 = [timestamps_s2[int(mono_date["S2"])]]

        # Keep the full (pre-subsample) S2 date sequence for debugging/visualization.
        position_days_all_raw = dates["S2"].clone() if "S2" in dates and dates["S2"] is not None else None
        bad_index = self.bad_frames.get(id_patch, []) if hasattr(self, "bad_frames") else []

        sample_from_S1 = True
        if sample_from_S1:
            if 'S1A' not in data or dates.get('S1A') is None:
                raise RuntimeError(f"S1A data/dates missing for patch {id_patch}.")

            # Some custom-built datasets may contain a temporary mismatch between S1A frame count
            # and dates-S1A table (e.g., interrupted rebuild). Align safely before sampling.
            n_data = int(data['S1A'].shape[0])
            n_dates = int(dates['S1A'].shape[0])
            n_s1a = min(n_data, n_dates)
            if n_s1a <= 0:
                raise RuntimeError(f"Empty S1A sequence for patch {id_patch}.")
            if n_data != n_dates:
                data['S1A'] = data['S1A'][:n_s1a, :, :, :]
                dates['S1A'] = dates['S1A'][:n_s1a]

            Num = min(35, n_s1a)
            # Use float linspace then clamp to avoid rare integer rounding overflow (e.g. index == n_s1a).
            t_sampled_ablation = torch.linspace(0, n_s1a - 1, steps=Num).round().long()
            t_sampled_ablation = torch.clamp(t_sampled_ablation, min=0, max=n_s1a - 1)

            data['S1A'] = data['S1A'][t_sampled_ablation, :, :, :]
            dates['S1A'] = dates['S1A'][t_sampled_ablation]

        # Deduplicate same-day SAR acquisitions by keeping the most informative frame.
        if 'S1A' in data and dates.get('S1A') is not None and data['S1A'] is not None:
            data['S1A'], dates['S1A'] = self._dedup_dates_keep_best_frame(data['S1A'], dates['S1A'], score_channels=2)
        if 'S1D' in data and dates.get('S1D') is not None and data['S1D'] is not None:
            data['S1D'], dates['S1D'] = self._dedup_dates_keep_best_frame(data['S1D'], dates['S1D'], score_channels=2)

        # Temporally subsample/trim the sequence

        t_sampled = self._subsample_sequence(data["S2"], self.bad_frames[id_patch])

        # Extract the subsampled time steps
        if 'S2' in self.sats:
            data["S2"] = data["S2"][t_sampled, :, :, :]
            data["S2"] = data["S2"][:, self.s2_channels, :, :]
            dates["S2"] = dates["S2"][t_sampled]
            if timestamps_s2 is not None:
                timestamps_s2 = [timestamps_s2[int(i)] for i in t_sampled.tolist()]

            if self.rescale:
                trans_scale = transforms.Normalize([0.5], [0.5])
                data['S2'] = trans_scale(data['S2']) # [-1, 1]

        # Extract the matched SAR frames
        if 'S1D' in self.sats:
            dates["S1D"], t_sampled_SAR = match_sequences_tensor(dates['S2'], dates['S1D'])
            data["S1D"] = data["S1D"][t_sampled_SAR, :, :, :]
        else:
            dates["S1D"] = None
            data["S1D"] = None

        if 'S1A' in self.sats:
            dates["S1A"], t_sampled_SAR = match_sequences_tensor(dates['S2'], dates['S1A'])
            data["S1A"] = data["S1A"][t_sampled_SAR, :, :, :]
        else:
            dates["S1A"] = None
            data["S1A"] = None

        cond = data["S1D"] if data["S1D"] is not None else data["S1A"]
        position_days_cond = dates["S1D"] if dates["S1D"] is not None else dates["S1A"]


        if self.mem16:
            data = {k: v.float() for k, v in data.items()}

        # masks for training
        masks_pool = np.load(self.mask_path + "/{}.npy".format(id_patch)) # [T, 1, H, W]
        masks_pool = torch.from_numpy(masks_pool).float()
        cloud_cover_all = (masks_pool > 0).float().mean(dim=(1, 2, 3))
        # randomly select "len(t_sampled)" frames from masks (T frames)
        if self.split == 'train':
            masks = self.select_random_frames(masks_pool, len(t_sampled)) # [len(t_sampled), 1, H, W]
        elif self.fixed_mask_dir:
            fixed = torch.from_numpy(np.load(os.path.join(self.fixed_mask_dir, f'{id_patch}.npy'))).float()
            retained = torch.tensor([i for i in range(len(masks_pool)) if i not in self.bad_frames[id_patch]], dtype=torch.long)
            masks = select_preserved_fixed_masks(fixed, len(masks_pool), retained, t_sampled)
        else:
            masks = self.select_fixed_frames(masks_pool, len(t_sampled))
        # masks: (0: clear; 1: Thick cloud; 2: Thin cloud; 3: Cloud shadow)
        masks = torch.where(masks > 0, 1.0, masks)
        cloud_cover_input = masks.mean(dim=(1, 2, 3))

        # Real cloud_mask for evaluation (used to maskout the cloud pixels in the target)
        cloud_mask = masks_pool[t_sampled].clone()
        cloud_mask = torch.where(cloud_mask > 0, 1.0, cloud_mask)
        cloud_cover_cloud = cloud_mask.mean(dim=(1, 2, 3))

        # frames_input
        frames_input = data["S2"].clone()
        flag = (masks == 1).expand_as(frames_input)
        frames_input[flag] = 1    # fill masked pixels with 1

        # Optional: hillshade prior (append to conditional inputs, e.g., SAR)
        hillshade_seq = None
        hillshade_azimuth_deg = None
        hillshade_altitude_deg = None
        if self.hillshade_cfg.enabled:
            H, W = int(frames_input.shape[-2]), int(frames_input.shape[-1])
            dem = load_dem_patch(
                self.hillshade_cfg.dem_dir, int(id_patch), self.hillshade_cfg.dem_filename_pattern,
                preserve_nodata=self.hillshade_cfg.algorithm_version == "corrected_v2",
                nodata_value=self.hillshade_cfg.dem_nodata,
            )
            if dem is None:
                if str(self.hillshade_cfg.on_missing).lower() == "error":
                    raise FileNotFoundError(
                        f"Hillshade is enabled but DEM is missing for patch {id_patch}. "
                        f"Expected a .npy file under {self.hillshade_cfg.dem_dir!r}."
                    )
                hs_hw = torch.zeros((H, W), dtype=torch.float32)
                hillshade_seq = hs_hw.unsqueeze(0).unsqueeze(0).repeat(frames_input.shape[0], 1, 1, 1)
            else:
                if self.hillshade_cfg.algorithm_version == "corrected_v2" and tuple(dem.shape) != (H, W):
                    raise ValueError("corrected_v2 requires DEM resampled onto the optical grid before loading")
                grid_north = dem_grid_north_azimuth(self.hillshade_cfg, int(id_patch), (H, W))
                dem = ensure_size_hw(dem, (H, W))
                if self.hillshade_cfg.dynamic:
                    if timestamps_s2 is None or len(timestamps_s2) != int(frames_input.shape[0]):
                        raise ValueError(
                            f"Dynamic hillshade requires one S2 timestamp per frame for patch {id_patch}, "
                            f"got timestamps={0 if timestamps_s2 is None else len(timestamps_s2)} "
                            f"frames={int(frames_input.shape[0])}."
                        )
                    latitude_deg, longitude_deg = (dem_grid_location(self.hillshade_cfg, int(id_patch))
                                                   or self._get_patch_latlon(int(id_patch)))
                    hillshade_t_hw, hillshade_azimuth_deg, hillshade_altitude_deg = compute_dynamic_hillshade_sequence(
                        dem_hw=dem,
                        timestamps=timestamps_s2,
                        latitude_deg=latitude_deg,
                        longitude_deg=longitude_deg,
                        hillshade_cfg=self.hillshade_cfg,
                        grid_north_azimuth_deg=grid_north,
                    )
                    # Unknown terrain is neutral conditioning, not a false cliff.
                    hillshade_t_hw = torch.nan_to_num(hillshade_t_hw, nan=0.5)
                    if str(self.hillshade_cfg.output_range).lower() == "minus1_1":
                        hillshade_t_hw = hillshade_t_hw * 2.0 - 1.0  # [0,1] -> [-1,1]
                    hillshade_seq = hillshade_t_hw.unsqueeze(1)  # (T,1,H,W)
                else:
                    hs_hw = compute_hillshade(
                        dem,
                        azimuth_deg=float(self.hillshade_cfg.azimuth_deg),
                        altitude_deg=float(self.hillshade_cfg.altitude_deg),
                        cellsize=self.hillshade_cfg.cellsize,
                        z_factor=float(self.hillshade_cfg.z_factor),
                        algorithm_version=self.hillshade_cfg.algorithm_version,
                        grid_north_azimuth_deg=grid_north,
                    )
                    hs_hw = torch.nan_to_num(hs_hw, nan=0.5)

                    if str(self.hillshade_cfg.output_range).lower() == "minus1_1":
                        hs_hw = hs_hw * 2.0 - 1.0  # [0,1] -> [-1,1]

                    hillshade_seq = hs_hw.unsqueeze(0).unsqueeze(0).repeat(frames_input.shape[0], 1, 1, 1)

            if self.hillshade_cfg.append_to_cond:
                if cond is None:
                    cond = hillshade_seq
                else:
                    cond = torch.cat([cond, hillshade_seq], dim=1)

        # days since the first observation in the sequence
        days = dates['S2'] - dates['S2'][0]

        # Keep a copy of the original (non-rescaled) day positions for visualization/debugging.
        position_days_raw = dates['S2'].clone()
        position_days_cond_raw = position_days_cond.clone() if position_days_cond is not None else None

        # if date_rescale: rescale each date to the closest multiple of 10
        if self.date_rescale:
            dates['S2'] = ((dates['S2'] / 10).round() * 10).int()
            # print(dates['S2'])

        # Assemble output
        out = {
            'x': frames_input,
            'cond': cond,
            'y': data["S2"],
            'masks': masks,      # (T x 1 x H x W)
            'position_days': dates['S2'],
            'position_days_raw': position_days_raw,
            'sequence_valid': torch.ones(len(position_days_raw), dtype=torch.bool),
            'position_days_all_raw': position_days_all_raw,
            't_sampled': t_sampled,
            'bad_index': torch.as_tensor(bad_index, dtype=torch.long),
            'cloud_cover_all': cloud_cover_all,
            'cloud_cover_input': cloud_cover_input,
            'cloud_cover_cloud': cloud_cover_cloud,
            'position_days_cond': position_days_cond,
            'position_days_cond_raw': position_days_cond_raw,
            'days': days,  # number of days since the first observation in the sequence, (T, )
            'sample_index': id_patch,
            'label': target,
            'c_index_rgb': self.c_index_rgb,
            'c_index_nir': self.c_index_nir,
            'cloud_mask': cloud_mask,
        }
        if hillshade_seq is not None:
            out['hillshade'] = hillshade_seq
            out['hillshade_geometry'] = hillshade_geometry_signature(self.hillshade_cfg)
        if hillshade_azimuth_deg is not None:
            out['hillshade_azimuth_deg'] = hillshade_azimuth_deg
        if hillshade_altitude_deg is not None:
            out['hillshade_altitude_deg'] = hillshade_altitude_deg

        return out


    def _subsample_sequence(self, sample: torch.Tensor, bad_index: list) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Filters/Subsamples the image time series stored in `sample` as follows (cf. `self.filter_settings` and
        `self.max_seq_length`):
        1) Extracts cloud-free images or extracts the longest consecutive cloud-free subsequence,
        2) selects a subsequence of cloud-free images such that the temporal difference between consecutive cloud-free
           images is at most `self.filter_settings.max_t_sampling` days,
        3) trims the sequence to a maximum temporal length.

        Args:
            sample:           torch.Tensor, (T, C, H, W), image time series.
            bad_index:        list, indices of the invalid frames.

        Returns:
            t_sampled:        torch.Tensor, length T.
        """

        # Generate a mask to exclude invalid frames:
        # a value of 1 indicates a valid frame, whereas a value of 0 marks an invalid frame
        seq_length = sample.shape[0]

        if self.filter_settings.type == 'cloud-free':
            # Indices of available and cloud-free images
            masks_valid_obs = torch.ones(seq_length, )
            masks_valid_obs[bad_index] = 0
            # masks_valid_obs = torch.from_numpy(sample['valid_obs'][:])

        # elif self.filter_settings.type == 'cloud-free_consecutive':
        #     subseq = self._longest_consecutive_seq(sample)
        #     masks_valid_obs = torch.from_numpy(sample['valid_obs'][:])
        #     masks_valid_obs[:subseq['start']] = 0
        #     masks_valid_obs[subseq['end'] + 1:] = 0
        else:
            masks_valid_obs = torch.ones(seq_length, )

        if self.filter_settings.get('return_valid_obs_only', True):
            t_sampled = masks_valid_obs.nonzero().view(-1)
        else:
            t_sampled = torch.arange(0, len(masks_valid_obs))

        if self.max_seq_length is not None and len(t_sampled) > self.max_seq_length:
            # Randomly select `self.max_seq_length` consecutive frames
            t_start = np.random.choice(np.arange(0, len(t_sampled) - self.max_seq_length + 1))
            t_end = t_start + self.max_seq_length
            t_sampled = t_sampled[t_start:t_end]

        return t_sampled

    def select_random_frames(self, mask, num_frames):
        T = mask.shape[0]
        indices = torch.randperm(T)[:num_frames]
        selected_frames = torch.index_select(mask, 0, indices)
        return selected_frames
    def select_fixed_frames(self, mask, num_frames):
        indices = torch.arange(0, num_frames)
        selected_frames = torch.index_select(mask, 0, indices)
        return selected_frames

def select_preserved_fixed_masks(fixed, original_count, retained_indices, selected_indices):
    """Old fixed files index the full cloud-filtered sequence, before random window trimming."""
    if len(fixed) == original_count:
        return fixed[selected_indices]
    if len(fixed) != len(retained_indices):
        raise ValueError('Fixed masks do not match original or cloud-filtered frame count')
    positions = torch.searchsorted(retained_indices, selected_indices)
    if torch.any(positions >= len(retained_indices)) or not torch.equal(retained_indices[positions], selected_indices):
        raise ValueError('Fixed masks cannot represent a selected non-clear frame')
    return fixed[positions]


def prepare_dates(date_dict, reference_date):
    """Date formating."""
    d = pd.DataFrame().from_dict(date_dict, orient="index")
    d = d[0].apply(
        lambda x: (
            datetime(int(str(x)[:4]), int(str(x)[4:6]), int(str(x)[6:]))
            - reference_date
        ).days
    )
    return d.values


def match_sequences_tensor(A, B):
    """
    Match each timestamp in A to the nearest timestamp in B.
    Handles duplicate values in A/B robustly and does not assume uniqueness.
    """
    if A.numel() == 0 or B.numel() == 0:
        return torch.empty_like(A), torch.empty_like(A, dtype=torch.long)

    A1 = A.view(-1).long()
    B1 = B.view(-1).long()
    M = int(A1.numel())

    indices = torch.empty((M,), dtype=torch.long)
    target_pos = torch.linspace(0, max(int(B1.numel()) - 1, 0), steps=M) if M > 1 else torch.tensor([0.0])

    for i in range(M):
        a = A1[i]
        diffs = torch.abs(B1 - a)
        best = torch.where(diffs == diffs.min())[0]
        if best.numel() == 1:
            indices[i] = best[0]
        else:
            # Tie-break by temporal position to keep mapping stable/ordered.
            t = float(target_pos[i].item())
            d = torch.abs(best.float() - t)
            indices[i] = best[torch.argmin(d)]

    C = B1[indices]
    return C.view_as(A), indices.view_as(A)
