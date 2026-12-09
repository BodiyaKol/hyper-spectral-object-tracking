"""Read-only access to the HOT2026 Google Drive folder through rclone.

Nothing is downloaded in full: ``list_recursive`` reads Drive metadata only and
``RemoteRangeFile`` fetches byte ranges on demand, so ``zipfile`` can read a
remote archive's directory, its small text files and one frame header without
transferring the whole archive.
"""

from __future__ import annotations

import atexit
import io
import json
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Self
from urllib.parse import quote

HOT2026_ROOT_FOLDER_ID = "1heJqpBgq42GpbH8y5TFF5IreE5lceqiW"
DEFAULT_REMOTE = "gdrive"
DEFAULT_BLOCK_SIZE = 1024 * 1024
# One request at open covers a zip's end record and central directory.
DEFAULT_TAIL_BYTES = 1024 * 1024

# rclone stderr fragments meaning "this remote is not configured"; retrying won't help.
_CONFIG_ERROR_MARKERS = (
	"didn't find section in config file",
	"not found in config file",
	"config file not found",
	"failed to create file system",
)


# Error fragments meaning the remote object does not exist (e.g. a dangling
# Drive shortcut); retrying will not help.
_MISSING_MARKERS = ("shortcut", "object not found", "file not found", "notfound", "404")


class RcloneError(RuntimeError):
	"""An rclone command failed after all retries."""


class RemoteNotFoundError(RcloneError):
	"""The remote file does not exist or is a dangling shortcut."""


class RcloneNotInstalledError(RcloneError):
	"""The rclone executable was not found."""


class RcloneConfigError(RcloneError):
	"""The rclone remote is missing or misconfigured."""


class RcloneRemote:
	"""Run read-only rclone commands against one Drive folder.

	Every command gets ``--drive-root-folder-id``, so paths are relative to that
	folder (``training/HSI-VIS/ball.zip``). ``--drive-shared-with-me`` is not used.
	"""

	def __init__(
		self,
		remote: str = DEFAULT_REMOTE,
		root_folder_id: str = HOT2026_ROOT_FOLDER_ID,
		rclone: str = "rclone",
		timeout: float = 120.0,
		list_timeout: float = 1800.0,
		retries: int = 3,
		backoff: float = 2.0,
		sleep: Callable[[float], None] = time.sleep,
	) -> None:
		if retries < 1:
			raise ValueError("retries must be at least 1")
		self.remote = remote.rstrip(":")
		self.root_folder_id = root_folder_id
		self.rclone = rclone
		self.timeout = timeout
		self.list_timeout = list_timeout
		self.retries = retries
		self.backoff = backoff
		self._sleep = sleep

	def _target(self, path: str = "") -> str:
		return f"{self.remote}:{path.lstrip('/')}"

	def _command(self, *args: str) -> list[str]:
		return [self.rclone, *args, "--drive-root-folder-id", self.root_folder_id]

	def _run(self, command: list[str], timeout: float) -> bytes:
		if shutil.which(self.rclone) is None:
			raise RcloneNotInstalledError(
				f"rclone executable {self.rclone!r} not found. Install it "
				"(https://rclone.org/install/) and configure a Drive remote; "
				"see docs/data_inventory.md."
			)
		last_error = ""
		for attempt in range(self.retries):
			try:
				result = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
			except FileNotFoundError as exc:
				raise RcloneNotInstalledError(f"Cannot start rclone: {exc}") from exc
			except subprocess.TimeoutExpired:
				last_error = f"timed out after {timeout:.0f} s"
			else:
				if result.returncode == 0:
					return result.stdout
				stderr = result.stderr.decode("utf-8", errors="replace").strip()
				if any(marker in stderr.lower() for marker in _CONFIG_ERROR_MARKERS):
					raise RcloneConfigError(
						f"rclone remote {self.remote!r} is not usable: {stderr}\n"
						f"Run `rclone config` and create a Drive remote named {self.remote!r} "
						"(scope drive.readonly); see docs/data_inventory.md."
					)
				if any(marker in stderr.lower() for marker in _MISSING_MARKERS):
					raise RemoteNotFoundError(f"{' '.join(command)}: {stderr}")
				last_error = f"exit code {result.returncode}: {stderr}"
			if attempt + 1 < self.retries:
				self._sleep(self.backoff * 2**attempt)
		shown = " ".join(command)
		raise RcloneError(f"{shown} failed after {self.retries} attempts: {last_error}")

	def list_recursive(self, folder: str = "") -> list[dict]:
		"""Return every file under the root folder (or one subfolder): ``Path``, ``Size``, ``ModTime``.

		Paths are always relative to the root folder, e.g. ``validation/HSI-NIR/bee2/0001.png``.
		"""
		folder = folder.strip("/")
		command = self._command("lsjson", "-R", "--files-only", self._target(folder))
		output = self._run(command, self.list_timeout)
		try:
			entries = json.loads(output.decode("utf-8"))
		except ValueError as exc:
			raise RcloneError(f"rclone lsjson returned invalid JSON: {exc}") from exc
		prefix = f"{folder}/" if folder else ""
		return [
			{
				"Path": prefix + entry["Path"],
				"Size": int(entry.get("Size", -1)),
				"ModTime": entry.get("ModTime"),
			}
			for entry in entries
		]

	def read_range(self, path: str, offset: int, count: int) -> bytes:
		"""Return ``count`` bytes of a remote file from ``offset`` (fewer at end of file)."""
		if offset < 0 or count < 0:
			raise ValueError("offset and count must be non-negative")
		if count == 0:
			return b""
		command = self._command(
			"cat", "--offset", str(offset), "--count", str(count), self._target(path)
		)
		return self._run(command, self.timeout)

	def copy(
		self,
		source: str,
		destination: str | Path,
		transfers: int = 16,
		checkers: int = 16,
		dry_run: bool = False,
	) -> list[str]:
		"""Copy a remote folder to a local one with ``rclone copy`` (progress on the terminal).

		Already copied, unchanged files are skipped by rclone, so an interrupted
		copy can be restarted. With ``dry_run`` only the command is returned.
		"""
		command = self._command(
			"copy",
			self._target(source),
			str(destination),
			"--transfers",
			str(transfers),
			"--checkers",
			str(checkers),
			"-P",
		)
		if dry_run:
			return command
		if shutil.which(self.rclone) is None:
			raise RcloneNotInstalledError(
				f"rclone executable {self.rclone!r} not found; see docs/data_inventory.md."
			)
		result = subprocess.run(command, check=False)
		if result.returncode != 0:
			raise RcloneError(f"{' '.join(command)} failed with exit code {result.returncode}")
		return command


def is_broken_link_error(exc: BaseException) -> bool:
	"""True for errors that mean the remote file is missing (dangling shortcut, 404)."""
	if isinstance(exc, RemoteNotFoundError):
		return True
	if isinstance(exc, (RcloneNotInstalledError, RcloneConfigError)):
		return False
	return isinstance(exc, RcloneError) and any(
		marker in str(exc).lower() for marker in _MISSING_MARKERS
	)


def _free_port() -> int:
	with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
		sock.bind(("127.0.0.1", 0))
		return sock.getsockname()[1]


class RcloneHttpRemote(RcloneRemote):
	"""Byte-range reads through ONE long-running ``rclone serve http`` process.

	``RcloneRemote.read_range`` starts a new rclone process (and Drive login and
	path lookup) for every read. This backend starts the server once, keeps its
	directory cache for the whole run, and sends HTTP ``Range`` requests over
	kept-alive connections (one ``requests.Session`` per thread). Listing and
	``copy`` still use the plain rclone commands. Use it as a context manager,
	or call ``start()``/``close()``; the server is also stopped at exit.
	Pass ``base_url`` to use an already running server (nothing is started).
	"""

	def __init__(
		self,
		*args,
		base_url: str | None = None,
		port: int | None = None,
		# rclone serve http needs ~30-40 s to start on the HOT2026 Drive folder.
		startup_timeout: float = 180.0,
		**kwargs,
	) -> None:
		# Many small reads over a long build: allow more attempts than single commands.
		kwargs.setdefault("retries", 6)
		super().__init__(*args, **kwargs)
		self.base_url = base_url.rstrip("/") if base_url else None
		self.port = port
		self.startup_timeout = startup_timeout
		self._process: subprocess.Popen | None = None
		self._log = None
		self._local = threading.local()

	def __enter__(self) -> Self:
		self.start()
		return self

	def __exit__(self, *exc_info) -> None:
		self.close()

	def _session(self):
		session = getattr(self._local, "session", None)
		if session is None:
			import requests

			session = requests.Session()
			self._local.session = session
		return session

	def _server_log(self) -> str:
		if self._log is None:
			return ""
		self._log.seek(0)
		return self._log.read().decode("utf-8", errors="replace").strip()

	def start(self) -> None:
		"""Start ``rclone serve http`` and wait until it answers (no-op if running)."""
		if self.base_url is not None:
			return
		import requests

		if shutil.which(self.rclone) is None:
			raise RcloneNotInstalledError(
				f"rclone executable {self.rclone!r} not found; see docs/data_inventory.md."
			)
		port = self.port or _free_port()
		command = self._command(
			"serve",
			"http",
			self._target(),
			"--addr",
			f"127.0.0.1:{port}",
			"--read-only",
			"--dir-cache-time",
			"72h",
			"--vfs-cache-mode",
			"off",
		)
		# Kept open for the server's lifetime (rclone writes to it); closed in close().
		self._log = tempfile.TemporaryFile()  # noqa: SIM115
		self._process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=self._log)
		atexit.register(self.close)
		url = f"http://127.0.0.1:{port}"
		deadline = time.monotonic() + self.startup_timeout
		while True:
			if self._process.poll() is not None:
				log = self._server_log()
				self.close()
				if any(marker in log.lower() for marker in _CONFIG_ERROR_MARKERS):
					raise RcloneConfigError(f"rclone remote {self.remote!r} is not usable: {log}")
				raise RcloneError(f"rclone serve http exited early: {log}")
			try:
				response = self._session().get(f"{url}/", timeout=5)
				if response.status_code < 500:
					self.base_url = url
					return
			except requests.RequestException:
				pass
			if time.monotonic() > deadline:
				log = self._server_log()
				self.close()
				raise RcloneError(
					f"rclone serve http not ready after {self.startup_timeout:.0f} s: {log}"
				)
			time.sleep(0.5)

	def close(self) -> None:
		"""Stop the server started by ``start()`` (servers given by ``base_url`` are left alone)."""
		process, self._process = self._process, None
		if process is not None:
			process.terminate()
			try:
				process.wait(timeout=10)
			except subprocess.TimeoutExpired:
				process.kill()
				process.wait()
			self.base_url = None
		if self._log is not None:
			self._log.close()
			self._log = None

	def url(self, path: str) -> str:
		"""Server URL of a remote path; names with ``&``, spaces, ``#`` are percent-encoded."""
		if self.base_url is None:
			raise RcloneError("HTTP server is not running; call start() first")
		return f"{self.base_url}/{quote(path.lstrip('/'), safe='/')}"

	def read_range(self, path: str, offset: int, count: int) -> bytes:
		"""``count`` bytes from ``offset`` via an HTTP Range request (fewer at end of file)."""
		import requests

		if offset < 0 or count < 0:
			raise ValueError("offset and count must be non-negative")
		if count == 0:
			return b""
		headers = {"Range": f"bytes={offset}-{offset + count - 1}"}
		last_error = ""
		for attempt in range(self.retries):
			# Reading the body is inside the try: Drive sometimes drops the connection
			# mid-transfer (IncompleteRead / ChunkedEncodingError); that is retried too.
			try:
				with self._session().get(
					self.url(path), headers=headers, timeout=self.timeout, stream=True
				) as response:
					status = response.status_code
					if status == 206:
						data = response.content
						expected = _expected_length(response, offset, count)
						if len(data) == expected:
							return data
						last_error = f"short body: {len(data)} of {expected} bytes"
					elif status == 416:
						return b""
					elif status == 200:
						# Only accept a full-body answer if it is no larger than asked;
						# never stream a whole multi-GB archive by accident.
						length = int(response.headers.get("Content-Length", -1))
						if 0 <= length <= count:
							return response.content[:count]
						raise RcloneError(f"{path}: server ignored the Range header")
					else:
						text = response.text[:300]
						lowered = text.lower()
						if status == 404 or any(marker in lowered for marker in _MISSING_MARKERS):
							raise RemoteNotFoundError(f"{path}: HTTP {status} {text}")
						last_error = f"HTTP {status}: {text}"
			except requests.RequestException as exc:
				last_error = f"{type(exc).__name__}: {exc}"
			if attempt + 1 < self.retries:
				self._sleep(self.backoff * 2**attempt)
		raise RcloneError(f"GET {path} failed after {self.retries} attempts: {last_error}")


def _expected_length(response, offset: int, count: int) -> int:
	"""Bytes a 206 answer must carry: ``count``, or less at the end of the file."""
	content_range = response.headers.get("Content-Range", "")
	total = content_range.rpartition("/")[2]
	if total.isdigit():
		return max(0, min(count, int(total) - offset))
	return count


class RemoteRangeFile(io.RawIOBase):
	"""Seekable, read-only file object over ``remote.read_range``.

	Data is fetched in aligned blocks (1 MB by default) and kept in a small
	LRU cache, so ``zipfile.ZipFile`` reads only the parts it needs. With
	``prefetch_tail`` the last bytes of the file are fetched in one request at
	open; for a zip this covers the end record and central directory. ``remote``
	is anything with ``read_range(path, offset, count) -> bytes``. ``requests``
	and ``bytes_fetched`` count the remote calls made.
	"""

	def __init__(
		self,
		remote,
		path: str,
		size: int,
		block_size: int = DEFAULT_BLOCK_SIZE,
		max_cached_blocks: int = 64,
		prefetch_tail: int = 0,
	) -> None:
		super().__init__()
		if size < 0:
			raise ValueError(f"Unknown or negative size for {path}: {size}")
		if block_size < 1 or max_cached_blocks < 1:
			raise ValueError("block_size and max_cached_blocks must be positive")
		self.remote = remote
		self.path = path
		self.size = int(size)
		self.block_size = int(block_size)
		self.max_cached_blocks = int(max_cached_blocks)
		self.bytes_fetched = 0
		self.requests = 0
		self._position = 0
		self._blocks: OrderedDict[int, bytes] = OrderedDict()
		self._tail_start = self.size
		self._tail = b""
		if prefetch_tail > 0 and self.size > 0:
			start = max(0, self.size - int(prefetch_tail))
			self._tail = self._fetch(start, self.size - start)
			self._tail_start = start

	def readable(self) -> bool:
		return True

	def seekable(self) -> bool:
		return True

	def writable(self) -> bool:
		return False

	def tell(self) -> int:
		self._checkClosed()
		return self._position

	def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
		self._checkClosed()
		if whence == io.SEEK_SET:
			position = offset
		elif whence == io.SEEK_CUR:
			position = self._position + offset
		elif whence == io.SEEK_END:
			position = self.size + offset
		else:
			raise ValueError(f"Invalid whence: {whence}")
		if position < 0:
			raise ValueError(f"Negative seek position {position}")
		self._position = position
		return position

	def _fetch(self, start: int, count: int) -> bytes:
		data = self.remote.read_range(self.path, start, count)
		self.requests += 1
		self.bytes_fetched += len(data)
		if len(data) != count:
			raise OSError(
				f"Short read from {self.path} at offset {start}: "
				f"expected {count} bytes, got {len(data)}"
			)
		return data

	def _block(self, index: int) -> bytes:
		block = self._blocks.get(index)
		if block is not None:
			self._blocks.move_to_end(index)
			return block
		start = index * self.block_size
		block = self._fetch(start, min(self.block_size, self.size - start))
		self._blocks[index] = block
		if len(self._blocks) > self.max_cached_blocks:
			self._blocks.popitem(last=False)
		return block

	def readinto(self, buffer) -> int:
		self._checkClosed()
		view = memoryview(buffer).cast("B")
		wanted = min(len(view), max(0, self.size - self._position))
		written = 0
		while written < wanted:
			if self._position >= self._tail_start:
				offset = self._position - self._tail_start
				chunk = self._tail[offset : offset + wanted - written]
				view[written : written + len(chunk)] = chunk
				written += len(chunk)
				self._position += len(chunk)
				continue
			index, start_in_block = divmod(self._position, self.block_size)
			block = self._block(index)
			# Stop at the prefetched tail so its bytes are never fetched twice.
			limit = min(wanted - written, self._tail_start - self._position)
			chunk = block[start_in_block : start_in_block + limit]
			view[written : written + len(chunk)] = chunk
			written += len(chunk)
			self._position += len(chunk)
		return written
