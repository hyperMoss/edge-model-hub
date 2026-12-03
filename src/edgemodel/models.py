from dataclasses import asdict, dataclass, field


class JsonRecord:
    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**value)


@dataclass
class ModelAsset(JsonRecord):
    id: str
    path: str
    real_path: str
    size_bytes: int
    source_app: str
    family: str
    quant: str
    task: str
    format: str
    engine: str
    quality_rank: int
    status: str = "ready"
    ephemeral: bool = False
    advisory_redundant: bool = False
    notes: str = ""
    inode_key: tuple | None = None
    identity: tuple | None = None
    parent_identity: tuple | None = None
    nlink: int = 1
    aliases: list[str] = field(default_factory=list)


@dataclass
class RuntimeInfo(JsonRecord):
    name: str
    binary: str | None
    version: str | None = None


@dataclass
class HardwareInfo(JsonRecord):
    architecture: str
    cpu: str
    memory_bytes: int | None
    disk_free_bytes: int
    disk_total_bytes: int
    metal: bool


@dataclass
class ProfileSpec(JsonRecord):
    task: str
    engine: str | None = None
    format: str | None = None
    preferred: list[str] = field(default_factory=list)
    vad_profile: str | None = None
    defaults: dict = field(default_factory=dict)


@dataclass
class ResolvedProfile(JsonRecord):
    profile: str
    task: str
    engine: str
    binary: str
    model_id: str
    model_path: str
    real_model_path: str
    vad_model_path: str | None
    ephemeral: bool
    defaults: dict


@dataclass
class GcCandidate(JsonRecord):
    id: str
    path: str
    size_bytes: int
    reason: str
    reclaimable_bytes: int = 0
    identity: tuple | None = None


@dataclass
class GcPlan(JsonRecord):
    safe: list[GcCandidate] = field(default_factory=list)
    advisory: list[GcCandidate] = field(default_factory=list)

    @classmethod
    def from_dict(cls, value):
        return cls(
            safe=[GcCandidate.from_dict(item) for item in value.get("safe", [])],
            advisory=[GcCandidate.from_dict(item) for item in value.get("advisory", [])],
        )
