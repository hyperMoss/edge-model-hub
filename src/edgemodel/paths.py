import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    home: Path
    config_dir: Path
    data_dir: Path
    scan_roots: tuple[Path, ...] | None

    @classmethod
    def from_env(cls):
        home = Path(os.environ.get("EDGEMODEL_HOME") or Path.home()).expanduser().absolute()
        roots = os.environ.get("EDGEMODEL_SCAN_ROOTS")
        if roots is not None:
            roots = json.loads(roots) if roots.lstrip().startswith("[") else roots.split(os.pathsep)
            if not isinstance(roots, list) or not all(isinstance(root, str) for root in roots):
                raise ValueError("EDGEMODEL_SCAN_ROOTS must contain a list of paths")
        return cls(
            home=home,
            config_dir=Path(os.environ.get("EDGEMODEL_CONFIG_DIR") or home / ".config/edgemodel").expanduser().absolute(),
            data_dir=Path(os.environ.get("EDGEMODEL_DATA_DIR") or home / ".local/share/edgemodel").expanduser().absolute(),
            scan_roots=None if roots is None else tuple(Path(root).expanduser() for root in roots if root),
        )

    @property
    def registry_path(self):
        return self.config_dir / "registry.json"

    @property
    def profiles_path(self):
        return self.config_dir / "profiles.json"

    @property
    def links_dir(self):
        return self.data_dir / "links"

    @property
    def models_dir(self):
        return self.data_dir / "models"
