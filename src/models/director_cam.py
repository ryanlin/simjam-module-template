"""One camera that shows whichever camera has the ball.

    {"name": "director-cam", "api": "rdk:component:camera",
     "model": "hackathons:sim-lab-green:director-cam",
     "attributes": {"cameras": ["wrist-cam", "sky-cam", ...]}}

During a `run` of the simjam-test service, the image is the active camera's:
the one the run is scoring, which changes when that camera loses the ball and
another still sees it (models/director.py). The camera's name is written in
the corner, so the cut from one camera to the next is visible. Between runs it
shows `default` (the first camera listed).

During a run the picture is the one the run itself just read, so watching this
camera adds no camera reads and does not slow the run. It updates as fast as
the run's loop, about twice a second. Between runs it reads the default camera.

Every picture is fitted into `width` x `height` (640x480 unless set), with
black bars if the source has another shape, so the stream keeps one size when
it cuts between cameras of different resolutions.
"""

import io
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple

from PIL import Image, ImageDraw
from typing_extensions import Self
from viam.components.camera import Camera
from viam.media.video import CameraMimeType, NamedImage
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName, ResponseMetadata
from viam.proto.component.camera import GetPropertiesResponse, IntrinsicParameters
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes, struct_to_dict

from models import live_view
from models.detect import read_color_image

WIDTH, HEIGHT = 640, 480
JPEG_QUALITY = 80


def camera_names(attrs: Mapping) -> List[str]:
    """The `cameras` attribute as a list of names, checked."""
    names = [str(name) for name in (attrs.get("cameras") or [])]
    if not names:
        raise ValueError('director-cam needs "cameras": a list of camera names')
    if len(set(names)) != len(names):
        raise ValueError("cameras lists the same camera twice")
    default = attrs.get("default")
    if default is not None and str(default) not in names:
        raise ValueError('"default" must be one of the cameras')
    for key in ("width", "height"):
        if key in attrs and int(attrs[key]) < 16:
            raise ValueError(f"{key} must be at least 16 pixels")
    return names


def choose(active: Optional[str], names: Sequence[str], default: str) -> str:
    """The camera to show: the active one if it is one of ours, else the default."""
    return active if active in names else default


def frame(picture: Image.Image, label: str, width: int = WIDTH, height: int = HEIGHT) -> bytes:
    """`picture` fitted into width x height with black bars, `label` in the corner, as JPEG."""
    picture = picture.convert("RGB")
    scale = min(width / picture.width, height / picture.height)
    size = (max(1, round(picture.width * scale)), max(1, round(picture.height * scale)))
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    if size != picture.size:
        picture = picture.resize(size, Image.BILINEAR)
    canvas.paste(picture, ((width - size[0]) // 2, (height - size[1]) // 2))
    if label:
        draw = ImageDraw.Draw(canvas)
        box = draw.textbbox((8, 6), label)
        draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(0, 0, 0))
        draw.text((8, 6), label, fill=(255, 255, 255))
    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


class DirectorCam(Camera, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "sim-lab-green"), "director-cam")

    cameras: Dict[str, Any]
    default: str
    width: int = WIDTH
    height: int = HEIGHT

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        resource = super().new(config, dependencies)
        resource.reconfigure(config, dependencies)
        return resource

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        return camera_names(struct_to_dict(config.attributes)), []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        attrs = struct_to_dict(config.attributes)
        names = camera_names(attrs)
        self.cameras = {name: dependencies[Camera.get_resource_name(name)] for name in names}
        self.default = str(attrs.get("default", names[0]))
        self.width = int(attrs.get("width", WIDTH))
        self.height = int(attrs.get("height", HEIGHT))

    def showing(self) -> str:
        """Name of the camera whose picture is being shown now."""
        return choose(live_view.get_active(), list(self.cameras), self.default)

    async def get_images(
        self,
        *,
        filter_source_names: Optional[Sequence[str]] = None,
        extra: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Tuple[Sequence[NamedImage], ResponseMetadata]:
        from viam.media.utils.pil import viam_to_pil_image

        name = self.showing()
        source = live_view.latest(name)
        if source is None:
            # No run is reading this camera now: read it ourselves.
            source = await read_color_image(self.cameras[name], timeout=timeout or 5.0)
        with viam_to_pil_image(source) as picture:
            data = frame(picture, name, self.width, self.height)
        metadata = ResponseMetadata()
        metadata.captured_at.GetCurrentTime()
        return [NamedImage("color", data, CameraMimeType.JPEG)], metadata

    async def get_point_cloud(
        self, *, extra: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None, **kwargs
    ) -> Tuple[bytes, str]:
        raise NotImplementedError("director-cam has no point cloud; it shows another camera's colour image")

    async def get_properties(self, *, timeout: Optional[float] = None, **kwargs) -> GetPropertiesResponse:
        return GetPropertiesResponse(
            supports_pcd=False,
            intrinsic_parameters=IntrinsicParameters(width_px=self.width, height_px=self.height),
            mime_types=[CameraMimeType.JPEG],
        )

    async def do_command(
        self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None, **kwargs
    ) -> Mapping[str, ValueTypes]:
        if command.get("command") == "showing":
            return {"showing": self.showing(), "active": live_view.get_active(), "cameras": list(self.cameras)}
        raise ValueError('Unknown command. Use {"command": "showing"}.')
