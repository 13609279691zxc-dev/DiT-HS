"""Compatibility layer for optional `prodict` dependency."""

try:
    from prodict import Prodict as _Prodict
except Exception:
    class _Prodict(dict):
        """Minimal Prodict-compatible mapping with attribute access."""

        def __getattr__(self, item):
            try:
                return self[item]
            except KeyError as e:
                raise AttributeError(item) from e

        def __setattr__(self, key, value):
            self[key] = value

        def __delattr__(self, item):
            try:
                del self[item]
            except KeyError as e:
                raise AttributeError(item) from e

        def to_dict(self, is_recursive: bool = True):
            if not is_recursive:
                return dict(self)
            out = {}
            for k, v in self.items():
                if isinstance(v, _Prodict):
                    out[k] = v.to_dict(is_recursive=True)
                else:
                    out[k] = v
            return out


Prodict = _Prodict
