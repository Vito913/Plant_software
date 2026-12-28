"""The page and its JSON, over HTTP.

Reading never waits for the plant; only talking does. The page itself holds nothing private, so it is served without
the token; everything else asks for it. Texts are sent as JSON and written by the page as text, never as HTML.
"""

import binascii
from collections.abc import Callable, Iterator
import contextlib
from datetime import datetime
from enum import Enum
import hmac
from pathlib import Path
import socket
import threading
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit

from flask import Flask, Response, abort, g, jsonify, request, send_from_directory
from flask.json.provider import DefaultJSONProvider
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException
from werkzeug.serving import BaseWSGIServer, WSGIRequestHandler, make_server

from src.inner_life.listening import is_name
from src.inner_life.opinions import SOMEONE
from src.inner_life.ports import ServiceError
from src.inner_life.types import Moment
from src.trials.record import read_trial, trials_in

from .config import is_this_computer
from .overview import overview_now
from .seeing import LARGEST_PHOTO, read_photo
from .service import BusyError, Service
from .views import (
    NAMELESS,
    WANTS_QUIET,
    body_now,
    character_now,
    feeling_now,
    find_moment,
    memories_now,
    opinions_now,
    own_mind_now,
    own_time_now,
    recent_moments,
    room_now,
    short,
    simulation_now,
    why,
)
from .world import WaterError

if TYPE_CHECKING:
    from .home import HomeRoom, Knobs

PAGE: Final = Path(__file__).resolve().parent / "page"
OPEN: Final = frozenset({"page", "page_file", "health"})
LARGEST_REQUEST: Final = 64_000  # bytes
LARGEST_SHOWN: Final = LARGEST_REQUEST + 4 * (LARGEST_PHOTO // 3 + 1)  # a photo in base64, with some words
FROM_HERE: Final = frozenset({None, "same-origin", "none"})  # what a browser says of the page that sends a request
MOST_LISTED: Final = 100
SLOW_CLIENT: Final = 30  # seconds without a byte
LONGEST_UPLOAD: Final = 60.0  # seconds for a whole photo
MOST_UPLOADS: Final = 4  # photos that come in at once
HEADERS: Final = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=(), display-capture=(), midi=(), usb=(), serial=(), hid=(), "
    "bluetooth=(), payment=(), publickey-credentials-get=(), screen-wake-lock=(), accelerometer=(), gyroscope=(), magnetometer=()",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


class _Json(DefaultJSONProvider):
    sort_keys = False

    @staticmethod
    def default(o: Any) -> Any:  # noqa: ANN401
        if isinstance(o, datetime):
            return o.isoformat()
        return o.value if isinstance(o, Enum) else DefaultJSONProvider.default(o)


def make_app(service: Service, token: str | None) -> Flask:
    """Make the web application. Without a token it answers only to names of this computer."""
    app = Flask(__name__, static_folder=None)
    app.json = _Json(app)
    app.config["MAX_CONTENT_LENGTH"] = LARGEST_REQUEST
    _guard(app, service, token)
    _serve_page(app)
    _serve_health(app, service, token)
    _serve_life(app, service)
    _serve_water(app, service)
    _serve_simulation(app, service)
    _serve_trials(app, service.config.trials_folder.expanduser())
    return app


def make_trials_app(folder: Path) -> Flask:
    """Make a web application that shows trials and nothing else, so that no plant has to live for it. Only for this computer."""
    app = Flask(__name__, static_folder=None)
    app.json = _Json(app)
    app.before_request(_only_for_this_computer)
    _answer_safely(app, lambda what, error: app.logger.error("%s: %s", what, type(error).__name__))
    _serve_page(app)
    app.get("/health")(lambda: jsonify(alive=True, only_trials=True))
    _serve_trials(app, folder)
    return app


def _knows(token: str | None) -> bool:
    kind, _, given = request.headers.get("Authorization", "").partition(" ")
    return token is None or (kind == "Bearer" and hmac.compare_digest(given.encode(), token.encode()))


def _neighbour(service: Service) -> str | None:
    kind, _, given = request.headers.get("Authorization", "").partition(" ")
    return service.neighbours.by_token(given) if kind == "Bearer" else None


def _guard(app: Flask, service: Service, token: str | None) -> None:
    """Decide who gets in, and answer every error as JSON."""

    @app.before_request
    def protect() -> None:
        if token is None:
            _only_for_this_computer()
        if request.method == "POST" and request.headers.get("Sec-Fetch-Site") not in FROM_HERE:
            abort(403, "only this page may send that")
        g.neighbour = _neighbour(service) if request.endpoint == "talk" else None  # its secret opens nothing else
        if request.endpoint not in OPEN and not g.neighbour and not _knows(token):
            abort(401, "a token is needed")

    _answer_safely(app, service.note_error)


def _only_for_this_computer() -> None:
    # Another site can make its own name point to this computer; the browser then still sends that name
    if not is_this_computer(_host() or ""):
        abort(403, "this page is only for this computer")


def _answer_safely(app: Flask, note_error: Callable[[str, Exception], object]) -> None:
    """Send the headers that keep other sites out, and answer every error as JSON."""

    @app.after_request
    def add_headers(response: Response) -> Response:
        response.headers.update(HEADERS)
        return response

    @app.errorhandler(HTTPException)
    def tell(error: HTTPException) -> tuple[Response, int]:
        return jsonify(error=error.description), error.code or 500

    @app.errorhandler(Exception)
    def fail(error: Exception) -> tuple[Response, int]:
        note_error("a request failed", error)
        return jsonify(error="something went wrong; see the health report"), 500


def _serve_page(app: Flask) -> None:
    """Serve the page itself, which holds nothing private."""

    @app.get("/")
    def page() -> Response:
        return send_from_directory(PAGE, "index.html")

    @app.get("/page/<name>")
    def page_file(name: str) -> Response:
        return send_from_directory(PAGE, name)


def _serve_health(app: Flask, service: Service, token: str | None) -> None:
    """Serve how it is. Without the token that is one word."""

    @app.get("/health")
    def health() -> tuple[Response, int]:
        told = service.health() if _knows(token) else {"alive": service.is_alive}
        return jsonify(told), 200 if service.is_alive else 503


def _serve_trials(app: Flask, folder: Path) -> None:
    """Serve what was tried with made-up friends. Nothing here changes a trial."""

    @app.get("/api/trials")
    def trials() -> Response:
        return jsonify(trials=trials_in(folder))

    @app.get("/api/trials/<name>")
    def trial(name: str) -> Response:
        if (found := read_trial(folder, name)) is None:
            abort(404, "there is no such trial")
        return jsonify({**found, "events": [event.model_dump() for event in found["events"]]})


def _serve_life(app: Flask, service: Service) -> None:  # noqa: C901 - one small function for each address
    """Serve talking, the present state, and the past."""
    life, store = service.life, service.store
    uploads = threading.BoundedSemaphore(MOST_UPLOADS)

    def answered(moment: Moment) -> Response:
        told = short(moment)
        note = WANTS_QUIET.format(service.config.name or "The plant") if told["silent"] == "wants_quiet" else None
        return jsonify(told | {"no_voice": None if told["said"] or note else service.outside.how_to_speak, "note": note})

    @app.post("/api/talk")
    def talk() -> Response:
        # Only JSON: another site cannot send that without asking first, and it gets no permission here
        given = _given()
        message, name = _message(service, given), _name(given)
        plant = service.neighbours.called(name)
        if g.neighbour not in {None, plant}:
            abort(403, "that is not your name")
        if (given.get("plant") is True) != (plant is not None):
            abort(400, "that is the name of another plant" if plant else "this plant does not know you")
        try:
            if plant:  # it hears the words, and nothing of what is behind them
                return jsonify(said=short(service.hear_plant(message, plant))["said"])
            return answered(service.talk(message, name))
        except BusyError as error:
            abort(503, str(error))

    @app.post("/api/show")
    def show() -> Response:
        request.max_content_length = LARGEST_SHOWN  # everything else stays at LARGEST_REQUEST
        if not uploads.acquire(blocking=False):
            abort(503, "too many photos come in at once")
        try:
            with _within(LONGEST_UPLOAD):
                given = _given()
        finally:
            uploads.release()
        message, name = _message(service, given, may_be_blank=True), _name(given)
        if service.neighbours.called(name):
            abort(400, "that is the name of another plant")
        try:
            return answered(service.show(read_photo(_bytes(given.get("photo"))), message, name))
        except ValueError as error:
            abort(400, str(error))
        except (BusyError, ServiceError) as error:
            abort(503, str(error))

    @app.post("/api/forget")
    def forget() -> Response:
        given = _given()
        name, text = given.get("name"), given.get("text")
        if not (isinstance(name, str) and isinstance(text, str)):
            abort(400, 'send {"name": "who", "text": "what it knows"}')
        try:
            return jsonify(ok=True) if service.forget(SOMEONE if name == NAMELESS else name, text) else abort(404, "it does not know that")
        except BusyError as error:
            abort(503, str(error))

    @app.post("/api/listen")
    def listen() -> Response:
        _given()  # so that another site cannot send it
        service.listen()
        return jsonify(ok=True)

    @app.get("/api/feeling")
    def feeling() -> Response:
        return jsonify(feeling_now(life, store, service.now()))

    @app.get("/api/character")
    def character() -> Response:
        return jsonify(character_now(life, store))

    @app.get("/api/body")
    def body() -> Response:
        return jsonify(body_now(life, store, service.now()))

    @app.get("/api/moments")
    def moments() -> Response:
        return jsonify(moments=recent_moments(store, service.now(), _limit()))

    @app.get("/api/why")
    def explain() -> Response:
        moment = find_moment(store, request.args.get("moment", ""))
        return jsonify(why(moment)) if moment else abort(404, "there is no such moment")

    @app.get("/api/opinions")
    def opinions() -> Response:
        return jsonify(opinions_now(life, service.now()))

    @app.get("/api/own-time")
    def own_time() -> Response:
        return jsonify(own_time_now(life, store, service.now(), _limit()) | {"is_on": service.outside.mind is not None})

    @app.get("/api/own-mind")
    def own_mind() -> Response:
        return jsonify(own_mind_now(life))

    @app.get("/api/overview")
    def overview() -> Response:
        return jsonify(overview_now(service))

    @app.get("/api/room")
    def room() -> Response:
        return jsonify(room_now(life))

    @app.get("/api/memories")
    def memories() -> Response:
        return jsonify(memories_now(store, life, service.now(), _limit()))


def _serve_water(app: Flask, service: Service) -> None:
    """Let people water a simulated plant."""

    @app.post("/api/water")
    def water() -> Response:
        name = _name(_given())
        if service.neighbours.called(name):
            abort(400, "that is the name of another plant")
        if service.water is None:
            abort(404, "nobody can water it from here")
        try:
            return jsonify(short(service.give_water(name)))
        except WaterError as error:
            abort(409, str(error))
        except BusyError as error:
            abort(503, str(error))


def _serve_simulation(app: Flask, service: Service) -> None:
    """Let people turn the knobs of a simulated room, and see before what that will do."""

    def room() -> "HomeRoom":
        return service.simulation or abort(404, "this plant does not live in a simulated room")

    def turned() -> "Knobs":
        try:
            return type(room().knobs).model_validate({**room().knobs.model_dump(), **_given()})
        except ValidationError as error:
            first = error.errors()[0]
            abort(400, f"{' '.join(map(str, first['loc'])) or 'knobs'}: {first['msg']}")

    @app.get("/api/simulation")
    def simulation() -> Response:
        return jsonify(simulation_now(room(), service.life.comfort, service.store, service.now()))

    @app.post("/api/simulation/forecast")
    def forecast() -> Response:
        return jsonify(forecast=room().forecast(turned()))

    @app.post("/api/simulation")
    def turn() -> Response:
        room().turn(turned())
        return simulation()


@contextlib.contextmanager
def _within(seconds: float) -> Iterator[None]:
    """Stop taking in the body of this request after some time; reading it then fails as if the sender had gone away."""
    client: socket.socket = request.environ["werkzeug.socket"]

    def hang_up() -> None:
        with contextlib.suppress(OSError):  # it was gone already
            client.shutdown(socket.SHUT_RD)

    timer = threading.Timer(seconds, hang_up)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


def _given() -> dict[str, Any]:
    """Return what was sent as a JSON object."""
    try:
        given = request.get_json()
    except RecursionError:
        abort(400, "that is nested too deeply")
    return given if isinstance(given, dict) else abort(400, "send a JSON object")


def _message(service: Service, given: dict[str, Any], *, may_be_blank: bool = False) -> str:
    message = given.get("message", "" if may_be_blank else None)
    if not isinstance(message, str):
        abort(400, 'send {"message": "your words"}')
    try:
        service.check(message, may_be_blank=may_be_blank)
    except ValueError as error:
        abort(400, str(error))
    return message


def _name(given: dict[str, Any]) -> str | None:
    name = given.get("name") or None
    if name is not None and not (isinstance(name, str) and is_name(name.strip())):
        abort(400, "a name has at most three words, of letters")
    return name and name.strip()


def _bytes(photo: object) -> bytes:
    if isinstance(photo, str):
        with contextlib.suppress(ValueError):  # also raised for letters outside ASCII
            return binascii.a2b_base64(photo, strict_mode=True)
    return abort(400, "send the photo as base64")


def _host() -> str | None:
    try:
        return urlsplit(f"//{request.headers.get('Host', '')}").hostname
    except ValueError:
        return None


def _limit() -> int:
    raw = request.args.get("limit", "20")
    if not (raw.isascii() and raw.isdecimal() and len(raw) < 6 and int(raw)):
        abort(400, "limit must be a whole number from 1")
    return min(int(raw), MOST_LISTED)


class _QuietHandler(WSGIRequestHandler):
    """Drops clients that say nothing, and logs no requests."""

    timeout = SLOW_CLIENT

    def log(self, type: str, message: str, *args: object) -> None:  # noqa: A002 signature of werkzeug
        """Log nothing: who asks what is private."""


class Website:
    """Serves the page in threads of its own. The address is taken at once, so that a used port is noticed early."""

    def __init__(self, app: Callable[..., Any], host: str, port: int) -> None:
        self._server: BaseWSGIServer = make_server(host, port, app, threaded=True, request_handler=_QuietHandler)
        self._server.daemon_threads = True  # type: ignore[attr-defined]
        self.port: int = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, name="web", daemon=True)

    def start(self) -> None:
        """Begin to answer."""
        self._thread.start()

    def stop(self) -> None:
        """Take no more requests."""
        self._server.shutdown()
        self._server.server_close()
