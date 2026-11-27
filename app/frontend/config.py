"""Resolve only the local restricted reader configuration."""

import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

READER = "insightagent_reader"
DATABASE = "insightagent_ai"
CONFIG_ERROR = "Check the local reporting reader configuration and private passfile."


class DashboardConfigError(ValueError):
    """The dashboard can display this message without exposing configuration values."""


@dataclass(frozen=True)
class ReaderSettings:
    socket: str
    port: int
    passfile: Path = field(repr=False)

    @classmethod
    def from_environment(
        cls, environment: Mapping[str, str] | None = None
    ) -> "ReaderSettings":
        """Accept local socket and passfile settings without disclosing their values."""
        env = os.environ if environment is None else environment
        host = env.get("PGHOST", "/tmp")
        if (
            env.get("PGDATABASE", DATABASE) != DATABASE
            or env.get("PGUSER", READER) != READER
            or env.get("PGREQUIREAUTH", "scram-sha-256") != "scram-sha-256"
            or not Path(host).is_absolute()
            or "," in host
            or any(
                env.get(key)
                for key in ("PGPASSWORD", "PGSERVICE", "PGHOSTADDR", "PGOPTIONS")
            )
        ):
            raise DashboardConfigError(CONFIG_ERROR)

        try:
            port = int(env.get("PGPORT", "5432"))
            passfile = Path(env["PGPASSFILE"]).expanduser().resolve()
            info = passfile.stat()
            if not (
                1 <= port <= 65535
                and stat.S_ISREG(info.st_mode)
                and info.st_uid == os.getuid()
                and not info.st_mode & 0o077
            ):
                raise ValueError
        except (KeyError, OSError, RuntimeError, ValueError):
            raise DashboardConfigError(CONFIG_ERROR) from None
        return cls(host, port, passfile)
