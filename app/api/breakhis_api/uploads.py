"""Parse the multipart upload entirely in memory with hard size limits. Nothing touches the disk."""
from dataclasses import dataclass, field

from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.requests import Request

from .config import MAX_UPLOAD_BYTES
from .errors import ApiError

MULTIPART_OVERHEAD_BYTES = 64 * 1024
MAX_FIELD_BYTES = 1024
MAX_PARTS = 8
MAX_FILENAME_CHARS = 200


@dataclass
class UploadedForm:
    fields: dict = field(default_factory=dict)
    file_bytes: bytes | None = None
    filename: str = ""


def clean_filename(raw: str) -> str:
    name = raw.replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(ch for ch in name if ch.isprintable())
    return name[:MAX_FILENAME_CHARS] or "upload"


class _Collector:
    def __init__(self):
        self.form = UploadedForm()
        self.parts = 0
        self.header_field = bytearray()
        self.header_value = bytearray()
        self.headers = {}
        self.buffer = bytearray()
        self.name, self.filename = "", None

    def on_part_begin(self):
        self.parts += 1
        if self.parts > MAX_PARTS:
            raise ApiError("invalid_request", "Too many form fields.")
        self.headers, self.buffer = {}, bytearray()

    def on_header_field(self, data, start, end):
        self.header_field += data[start:end]

    def on_header_value(self, data, start, end):
        self.header_value += data[start:end]

    def on_header_end(self):
        self.headers[bytes(self.header_field).lower()] = bytes(self.header_value)
        self.header_field, self.header_value = bytearray(), bytearray()

    def on_headers_finished(self):
        _, options = parse_options_header(self.headers.get(b"content-disposition", b""))
        self.name = options.get(b"name", b"").decode("utf-8", "replace")
        filename = options.get(b"filename")
        self.filename = None if filename is None else filename.decode("utf-8", "replace")

    def on_part_data(self, data, start, end):
        self.buffer += data[start:end]
        is_file = self.filename is not None or self.name == "file"
        if len(self.buffer) > (MAX_UPLOAD_BYTES if is_file else MAX_FIELD_BYTES):
            if is_file:
                raise ApiError("too_large", "The photo is larger than 20 MB.")
            raise ApiError("invalid_request", f"Form field '{self.name[:40]}' is too long.")

    def on_part_end(self):
        name, filename = self.name, self.filename
        if name == "file":
            if self.form.file_bytes is not None:
                raise ApiError("invalid_request", "Send exactly one photo per prediction.")
            self.form.file_bytes = bytes(self.buffer)
            self.form.filename = clean_filename(filename or "")
        elif filename is None and name:
            self.form.fields[name] = bytes(self.buffer).decode("utf-8", "replace").strip()
        self.buffer = bytearray()


async def read_form(request: Request) -> UploadedForm:
    content_type, options = parse_options_header(request.headers.get("content-type", ""))
    boundary = options.get(b"boundary")
    if content_type != b"multipart/form-data" or not boundary:
        raise ApiError("unsupported_media", "Send the photo as multipart/form-data with a 'file' field.")
    max_body = MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > max_body:
        raise ApiError("too_large", "The photo is larger than 20 MB.")
    collector = _Collector()
    callbacks = {name: getattr(collector, name) for name in (
        "on_part_begin", "on_part_data", "on_part_end", "on_header_field", "on_header_value", "on_header_end",
        "on_headers_finished")}
    parser = MultipartParser(boundary, callbacks)
    received = 0
    try:
        async for chunk in request.stream():
            received += len(chunk)
            if received > max_body:
                raise ApiError("too_large", "The photo is larger than 20 MB.")
            parser.write(chunk)
        parser.finalize()
    except ApiError:
        raise
    except Exception:
        raise ApiError("invalid_request", "The multipart body is malformed.") from None
    return collector.form
