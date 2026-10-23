"""Camera player: browse archived camera images by camera name and time.

Run:
    python apps/camera_player.py

Controls:
    camera, time    type, then press 'Load' (time is local: 'now' or e.g. 2026-10-13 17:00:00);
                    start values from the 'player' block of camera_config.json
                    (default_camera null: start without loading)
                    the camera may be typed in part ('92', 'cmp-c9'): matches from
                    camera_config.json show in the status line while typing, and a
                    unique match is completed to the full name on Enter or 'Load'
    < shot, shot >  one shot back / forward
    - jump, + jump  jump back / forward by 'jump [s]' seconds
    Play, Stop      step forward continuously
    colormap        steps through COLORMAPS (nipy_spectral, jet, viridis, inferno, gray)
    Live            shows the newest image of the camera every LIVE_INTERVAL_MS (300 ms),
                    status line shows its age; Stop, Load, stepping or jumping end it,
                    then the hour of the last live shot is listed so you can step back

Lineouts (right panel, two independent ones):
    horizontal / vertical   direction of the lineout
    position                centre of the band that is averaged
    width                   width of that band (one pixel up to the full image)
    no fit / gauss /        fit of that lineout (lb.fit_beam_1D), written into the plot:
    supergauss              gauss: centre x0 and 1/e^2 diameter D,
                            supergauss: centre x0, FWHM and order
    track peak              on: both bands follow the beam, each frame; the band
                            centres are the peak of the image after gaussian
                            smoothing (TRACK_SMOOTHING_SIGMA_PX, 10 px)
    Each lineout is the mean over its band (lb.cross_section, which also adds
    the band as an overlay on the image), plotted with lb.plot_1D. The image
    and its overlays are drawn with lb.plot_2D.

The hour folder is listed once on 'Load' (about 1 s); stepping, jumping and
playing then only read one png per frame (about 0.1 s). Crossing into the
next or previous hour lists that hour folder.

The colour scale and the lineout y axis are fixed on 'Load' (0 .. peak of
the first image), so brightness changes between shots stay visible.

Standalone .exe (no Python needed on the target PC), with PyInstaller:
    python -m pip install pyinstaller
    set OUT=%LOCALAPPDATA%\\camera_player_build
    python -m PyInstaller --noconfirm --name camera_player --distpath %OUT%\\dist ^
        --workpath %OUT%\\build --specpath %OUT% apps\\camera_player.py
    copy src\\laser_beam\\io\\config\\camera_config.json %OUT%\\dist\\camera_player\\

    - build into a short path outside OneDrive: long paths (> 260 characters) make the build fail
    - the result is the folder dist\\camera_player (~220 MB); start camera_player.exe in it
    - camera_config.json sits next to the .exe and can be edited there without a rebuild
    - add --windowed to hide the console window (errors are then not visible)
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider, TextBox
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

import laser_beam as lb
from laser_beam.io import io_camera_archiver


# standalone .exe (PyInstaller): read camera_config.json from the folder of the .exe,
# so it can be edited there without a rebuild; the loader reads the same path
if getattr(sys, 'frozen', False):
    io_camera_archiver.CAMERA_CONFIG_PATH = Path(sys.executable).parent / 'camera_config.json'


# start values of the text boxes; camera and time are normally taken from the
# 'player' block of camera_config.json, these are only used if it is missing
DEFAULT_CAMERA = 'L1-CMP-C91'
DEFAULT_TIME = 'now'
DEFAULT_JUMP_SECONDS = '10'

# time between frames while playing, in ms (one png read takes ~100 ms)
PLAY_INTERVAL_MS = 100

# time between two looks for a newer image in live mode, in ms
LIVE_INTERVAL_MS = 300

# most matches listed in the status line while typing a camera name
MAX_MATCHES_SHOWN = 8

# track peak: gaussian smoothing before taking the peak, sigma in pixels
TRACK_SMOOTHING_SIGMA_PX = 10

# colormaps the colormap button steps through, first one is the start value
COLORMAPS = ['nipy_spectral', 'jet', 'viridis', 'inferno', 'gray']

# colour of the fit curve and its results
FIT_COLOR = 'red'

# the two lineouts: start orientation, start width in pixels, colours
LINEOUT_SETTINGS = [
    {'orientation': 'horizontal', 'width_px': 10, 'band_color': 'white', 'line_color': 'black'},
    {'orientation': 'vertical', 'width_px': 10, 'band_color': 'cyan', 'line_color': 'black'},
]


# all camera names listed in camera_config.json, all domains (empty list if there is no config)
def read_camera_names() -> list:
    config_path = io_camera_archiver.CAMERA_CONFIG_PATH
    if not config_path.is_file():
        return []

    with open(config_path, 'r', encoding='utf-8') as file:
        camera_config = json.load(file)

    # collect the cameras of every domain (L1, L2, ...)
    camera_names = []
    for domain in camera_config.get('domains', {}).values():
        for camera in domain.get('cameras', {}):
            camera_names.append(camera)

    camera_names = sorted(camera_names)
    return camera_names


# start camera and start time from the 'player' block of camera_config.json
def read_player_defaults() -> dict:
    """
    Return {'camera': str or None, 'time': str}.

    camera None means: start without loading (default_camera null in the config).
    Without a config or without a 'player' block, DEFAULT_CAMERA and DEFAULT_TIME are used.
    """
    defaults = {'camera': DEFAULT_CAMERA, 'time': DEFAULT_TIME}

    config_path = io_camera_archiver.CAMERA_CONFIG_PATH
    if not config_path.is_file():
        return defaults

    with open(config_path, 'r', encoding='utf-8') as file:
        camera_config = json.load(file)

    player_settings = camera_config.get('player')
    if player_settings is None:
        return defaults

    # default_camera may be null (start without loading), so take it as it is
    if 'default_camera' in player_settings:
        defaults['camera'] = player_settings['default_camera']
    if player_settings.get('default_time') is not None:
        defaults['time'] = str(player_settings['default_time'])

    return defaults


# time typed by the user: 'now' (current local time) or anything pandas reads
def read_time(text: str) -> pd.Timestamp:
    text = text.strip()
    if text.lower() == 'now':
        return pd.Timestamp.now().floor('s')
    return pd.Timestamp(text)


# camera names that match a typed text, best matches only
def match_cameras(text: str, camera_names: list) -> list:
    """
    Find the camera names that match a (partial) typed name, ignoring case.

    Three rules, the first one that finds anything wins:
    1. the full name, e.g. 'l1-cmp-c92'
    2. the camera number, e.g. '92' or 'c92' -> 'L1-CMP-C92' (but not 'L1-PL6-C920')
    3. any part of the name, e.g. 'cmp' -> 'L1-CMP-C91', 'L1-CMP-C92'
    """
    text = text.strip().lower()
    if text == '':
        return []

    # 1. full name
    for name in camera_names:
        if name.lower() == text:
            return [name]

    # 2. camera number at the end of the name: '-c92' or '-92'
    number_matches = []
    for name in camera_names:
        lower_name = name.lower()
        if lower_name.endswith('-c' + text) or lower_name.endswith('-' + text):
            number_matches.append(name)
    if len(number_matches) > 0:
        return number_matches

    # 3. any part of the name
    part_matches = []
    for name in camera_names:
        if text in name.lower():
            part_matches.append(name)
    return part_matches


# dimension that a lineout averages over
def averaged_dim(orientation: str) -> str:
    # the image shows 'y' left-right and 'x' bottom-top:
    # a horizontal lineout runs along 'y' and averages a band of 'x', a vertical one the other way round
    if orientation == 'horizontal':
        return 'x'
    else:
        return 'y'


# position of the beam: peak of the image after gaussian smoothing
def smoothed_peak(data, sigma_px: float) -> dict:
    """
    Return the beam position as {'x': ..., 'y': ...} in the units of the coordinates.

    The smoothing averages pixel noise and hot pixels away, so the peak follows
    the bright part of the beam rather than single pixels.
    """
    # smooth the pixel values (sigma in pixels, same in both directions)
    smoothed = gaussian_filter(data.values, sigma=sigma_px)

    # row and column of the largest smoothed value
    row, column = np.unravel_index(np.argmax(smoothed), smoothed.shape)

    # rows are 'x', columns are 'y' (dims of the DataArray)
    peak = {
        'x': float(data.coords['x'].values[row]),
        'y': float(data.coords['y'].values[column]),
    }
    return peak


# forget what lb.plot_1D remembered on an axes (units, axis names), so it can be reused for new data
def reset_plot_1D_axes(ax):
    ax.clear()
    ax._target_x_units = None
    ax._target_y_units = None
    ax._x_names_list = []
    ax._y_names_list = []


class CameraPlayer:
    """
    One window: image and navigation on the left, two lineouts on the right.

    State:
        images  pd.Series of file paths indexed by shot time, one hour folder
        index   position of the shown shot in images
        data    the shown image as a DataArray
    """

    def __init__(self):
        # state
        self.camera = None              # full name of the loaded camera
        self.images = None
        self.index = 0
        self.data = None
        self.image_artist = None
        self.value_max = 1.0            # fixed colour scale / lineout y range, set on Load
        self.playing = False
        self.updating_sliders = False   # True while the sliders are set from code, not by the user
        self.live = False               # True while Live shows the newest images
        self.live_path = None           # file shown by the last live tick
        self.colormap = COLORMAPS[0]
        self.colorbar_outdated = True   # True when the colour bar has to be drawn again (Load, new colormap)

        # camera names for completion
        self.camera_names = read_camera_names()

        # start values of camera and time box, from the 'player' block of camera_config.json
        player_defaults = read_player_defaults()
        self.start_camera = player_defaults['camera']          # None: start without loading
        if self.start_camera is None:
            self.start_camera_text = ''
        else:
            self.start_camera_text = self.start_camera
        self.start_time_text = player_defaults['time']

        # figure: image left, lineouts right, controls below
        self.fig = plt.figure(figsize=(15, 9))
        self.ax_image = self.fig.add_axes([0.05, 0.30, 0.38, 0.62])
        self.ax_colorbar = self.fig.add_axes([0.44, 0.30, 0.012, 0.62])

        # ---- navigation controls, below the image ----

        # row 1: camera, colormap (one button that steps through COLORMAPS), live view
        ax_camera = self.fig.add_axes([0.08, 0.19, 0.13, 0.04])
        ax_colormap = self.fig.add_axes([0.23, 0.19, 0.16, 0.04])
        ax_live = self.fig.add_axes([0.41, 0.19, 0.06, 0.04])
        self.box_camera = TextBox(ax_camera, 'camera ', initial=self.start_camera_text)
        self.button_colormap = Button(ax_colormap, f'colormap: {self.colormap}')
        self.button_live = Button(ax_live, 'Live')

        # row 2: time, load
        ax_time = self.fig.add_axes([0.08, 0.125, 0.31, 0.04])
        ax_load = self.fig.add_axes([0.41, 0.125, 0.06, 0.04])
        self.box_time = TextBox(ax_time, 'time ', initial=self.start_time_text)
        self.button_load = Button(ax_load, 'Load')

        # row 3: jump size, stepping, play / stop
        ax_jump = self.fig.add_axes([0.08, 0.06, 0.03, 0.04])
        ax_jump_back = self.fig.add_axes([0.12, 0.06, 0.05, 0.04])
        ax_step_back = self.fig.add_axes([0.18, 0.06, 0.05, 0.04])
        ax_play = self.fig.add_axes([0.24, 0.06, 0.05, 0.04])
        ax_stop = self.fig.add_axes([0.30, 0.06, 0.05, 0.04])
        ax_step_forward = self.fig.add_axes([0.36, 0.06, 0.05, 0.04])
        ax_jump_forward = self.fig.add_axes([0.42, 0.06, 0.05, 0.04])
        self.box_jump = TextBox(ax_jump, 'jump [s] ', initial=DEFAULT_JUMP_SECONDS)
        self.button_jump_back = Button(ax_jump_back, '- jump')
        self.button_step_back = Button(ax_step_back, '< shot')
        self.button_play = Button(ax_play, 'Play')
        self.button_stop = Button(ax_stop, 'Stop')
        self.button_step_forward = Button(ax_step_forward, 'shot >')
        self.button_jump_forward = Button(ax_jump_forward, '+ jump')

        # status line for messages and errors
        self.status = self.fig.text(0.05, 0.01, '', fontsize=9)

        # ---- lineout panel, right ----

        # plot area of each lineout (top one first)
        plot_bottoms = [0.66, 0.30]

        # controls of each lineout: radio buttons left, two sliders middle, fit toggle right
        control_bottoms = [0.14, 0.03]

        self.lineouts = []
        for number in range(2):
            settings = LINEOUT_SETTINGS[number]
            plot_bottom = plot_bottoms[number]
            control_bottom = control_bottoms[number]

            ax_plot = self.fig.add_axes([0.55, plot_bottom, 0.42, 0.26])

            ax_radio = self.fig.add_axes([0.55, control_bottom, 0.07, 0.08])
            ax_position = self.fig.add_axes([0.70, control_bottom + 0.05, 0.15, 0.025])
            ax_width = self.fig.add_axes([0.70, control_bottom + 0.01, 0.15, 0.025])
            ax_fit = self.fig.add_axes([0.90, control_bottom, 0.08, 0.08])

            # start with a dummy range, the real one is set on Load from the image
            radio = RadioButtons(ax_radio, ['horizontal', 'vertical'])
            radio.set_active(['horizontal', 'vertical'].index(settings['orientation']))
            slider_position = Slider(ax_position, f'{number + 1}: position ', 0.0, 1.0, valinit=0.5)
            slider_width = Slider(ax_width, f'{number + 1}: width ', 0.0, 1.0, valinit=0.1)
            radio_fit = RadioButtons(ax_fit, ['no fit', 'gauss', 'supergauss'])

            # name the radio box like the band label on the image, so controls and band can be matched
            ax_radio.set_title(f"lineout {number + 1}", fontsize=9)

            radio.on_clicked(self.on_orientation_changed)
            slider_position.on_changed(self.on_lineout_slider_changed)
            slider_width.on_changed(self.on_lineout_slider_changed)
            radio_fit.on_clicked(self.on_fit_changed)

            lineout = {
                'number': number + 1,
                'orientation': settings['orientation'],
                'width_px': settings['width_px'],
                'band_color': settings['band_color'],
                'line_color': settings['line_color'],
                'ax_plot': ax_plot,
                'radio': radio,
                'slider_position': slider_position,
                'slider_width': slider_width,
                'radio_fit': radio_fit,
            }
            self.lineouts.append(lineout)

        # toggle: bands follow the beam (projection peak) on every frame
        ax_track = self.fig.add_axes([0.70, 0.225, 0.10, 0.04])     # left edge lines up with the sliders
        self.check_track = CheckButtons(ax_track, ['track peak'], [False])
        self.check_track.on_clicked(self.on_track_toggled)

        # ---- connect ----

        # camera completion
        self.box_camera.on_text_change(self.on_camera_typing)
        self.box_camera.on_submit(self.on_camera_submit)

        # buttons
        self.button_load.on_clicked(self.on_load)
        self.button_jump_back.on_clicked(self.on_jump_back)
        self.button_step_back.on_clicked(self.on_step_back)
        self.button_play.on_clicked(self.on_play)
        self.button_stop.on_clicked(self.on_stop)
        self.button_step_forward.on_clicked(self.on_step_forward)
        self.button_jump_forward.on_clicked(self.on_jump_forward)
        self.button_colormap.on_clicked(self.on_colormap_clicked)
        self.button_live.on_clicked(self.on_live)

        # timer for playing, started by Play
        self.timer = self.fig.canvas.new_timer(interval=PLAY_INTERVAL_MS)
        self.timer.add_callback(self.on_timer)

        # timer for live mode, started by Live
        self.live_timer = self.fig.canvas.new_timer(interval=LIVE_INTERVAL_MS)
        self.live_timer.add_callback(self.on_live_timer)

    # -------------------------------------------------------------------------
    # button callbacks
    # -------------------------------------------------------------------------

    # while typing: list the matching cameras in the status line
    def on_camera_typing(self, text: str):
        matches = match_cameras(text, self.camera_names)

        if len(matches) == 0:
            self.set_status('no camera in camera_config.json matches')
        elif len(matches) <= MAX_MATCHES_SHOWN:
            self.set_status('matches: ' + ', '.join(matches))
        else:
            self.set_status(f'{len(matches)} matches: ' + ', '.join(matches[:MAX_MATCHES_SHOWN]) + ', ...')

    # Enter in the camera box: complete a unique match to the full name
    def on_camera_submit(self, text: str):
        self.complete_camera_name()

    # list the hour of the typed time and show the nearest shot
    def on_load(self, event=None):
        self.stop_playing()
        self.stop_live(relist=False)     # Load lists its own hour

        # camera: complete the typed text, stop if it is not one camera
        camera = self.complete_camera_name()
        if camera is None:
            return
        self.camera = camera

        # time: 'now' or a time; a typo in the box ends up in the status line
        try:
            time = read_time(self.box_time.text)
        except ValueError:
            self.set_status(f"can't read the time '{self.box_time.text}', use 'now' or e.g. 2026-10-13 17:00:00")
            return

        found = self.go_to_time(time)
        if found:
            # new camera or new image size: rebuild the image, colour scale and lineout ranges
            self.image_artist = None
            self.show()

    # stepping and jumping first end live mode, then work from the listed hour
    def on_step_back(self, event=None):
        self.stop_live()
        self.step(-1)

    def on_step_forward(self, event=None):
        self.stop_live()
        self.step(+1)

    def on_jump_back(self, event=None):
        self.stop_live()
        self.jump(-self.jump_seconds())

    def on_jump_forward(self, event=None):
        self.stop_live()
        self.jump(+self.jump_seconds())

    def on_play(self, event=None):
        self.stop_live()
        if self.images is None:
            return
        self.playing = True
        self.timer.start()

    def on_stop(self, event=None):
        self.stop_playing()
        self.stop_live()

    # Live: show the newest image of the camera, every LIVE_INTERVAL_MS
    def on_live(self, event=None):
        self.stop_playing()

        # camera: complete the typed text, stop if it is not one camera
        camera = self.complete_camera_name()
        if camera is None:
            return
        self.camera = camera

        # first live frame fixes colour scale, lineout y range and slider ranges (as Load)
        self.image_artist = None
        self.live = True
        self.live_path = None
        self.set_status(f'live: looking for the newest image of {camera} ...')

        # first frame right away, then on the timer
        self.on_live_timer()
        if self.live:
            self.live_timer.start()

    # one live tick: show the newest image if it is new
    def on_live_timer(self):
        if not self.live:
            return

        # archive problems (no access, network down, camera in no domain): stop live, say why
        try:
            file_path = lb.find_latest_camera_image_in_archiver(self.camera)
        except (OSError, ValueError) as error:
            self.stop_live(relist=False)
            self.set_status(f'live stopped, {type(error).__name__}: {error}')
            return

        # camera off: keep the last image
        if file_path is None:
            self.set_status(f'live: no images of {self.camera} in this or the previous hour')
            return

        # nothing new since the last tick: no redraw
        if file_path == self.live_path:
            return

        self.live_path = file_path
        self.show_file(file_path)

        # age of the shown image: large or growing = camera stopped or clocks differ
        shot_time = pd.Timestamp(self.data.attrs['time'])
        age_seconds = (pd.Timestamp.now() - shot_time).total_seconds()
        self.set_status(f'live: {self.camera}, newest image {age_seconds:.1f} s old')

    # one frame while playing; stop at the end of the data
    def on_timer(self):
        moved = self.step(+1)
        if not moved:
            self.stop_playing()

    # a lineout slider was moved by the user: redraw the lineouts of the shown image
    def on_lineout_slider_changed(self, value):
        if self.updating_sliders:
            return
        self.update_lineouts()
        self.fig.canvas.draw_idle()

    # colormap button: switch to the next colormap in COLORMAPS (after the last one, back to the first)
    def on_colormap_clicked(self, event=None):
        position = COLORMAPS.index(self.colormap)
        next_position = (position + 1) % len(COLORMAPS)
        self.colormap = COLORMAPS[next_position]
        self.button_colormap.label.set_text(f'colormap: {self.colormap}')

        # redraw image and colour bar with the new colormap
        if self.data is None:
            return
        self.colorbar_outdated = True
        self.update_lineouts()
        self.fig.canvas.draw_idle()

    # fit model of a lineout changed (no fit / gauss / supergauss): redraw the lineouts
    def on_fit_changed(self, label):
        if self.data is None:
            return
        self.update_lineouts()
        self.fig.canvas.draw_idle()

    # track peak switched on or off: redraw, so the bands jump to the beam right away
    def on_track_toggled(self, label):
        if self.data is None:
            return
        self.update_lineouts()
        self.fig.canvas.draw_idle()

    # a lineout changed orientation: its position slider now runs along the other axis
    def on_orientation_changed(self, label):
        if self.data is None:
            return

        for lineout in self.lineouts:
            orientation = lineout['radio'].value_selected
            if orientation != lineout['orientation']:
                lineout['orientation'] = orientation
                self.reset_lineout_sliders(lineout)

        self.update_lineouts()
        self.fig.canvas.draw_idle()

    # -------------------------------------------------------------------------
    # navigation
    # -------------------------------------------------------------------------

    # list the hour folder that contains `time` and select the nearest shot
    def go_to_time(self, time) -> bool:
        camera = self.camera
        self.set_status(f'listing {camera} around {time} ...')

        # archive problems end up in the status line, not in a crash:
        # OSError = no images / no access to the share / network down, ValueError = camera in no domain
        try:
            images = lb.list_camera_images_in_archiver(camera, time)
        except (OSError, ValueError) as error:
            self.set_status(f'{type(error).__name__}: {error}')
            return False

        # nearest shot to the wanted time
        position = images.index.get_indexer([time], method='nearest')[0]

        self.images = images
        self.index = int(position)
        self.set_status(f'{camera}: {len(images)} shots in this hour')
        return True

    # move by n shots; crosses into the next / previous hour folder if needed
    def step(self, n: int) -> bool:
        if self.images is None:
            return False

        new_index = self.index + n

        # still inside the listed hour
        if 0 <= new_index < len(self.images):
            self.index = new_index
            self.show()
            return True

        # past the end: list the next hour and start at its first shot
        if new_index >= len(self.images):
            next_hour = self.images.index[-1].floor('h') + pd.Timedelta('1h')
            found = self.go_to_time(next_hour)
            if not found:
                return False
            self.index = 0
            self.show()
            return True

        # before the start: list the previous hour and start at its last shot
        previous_hour = self.images.index[0].floor('h') - pd.Timedelta('1ns')
        found = self.go_to_time(previous_hour)
        if not found:
            return False
        self.index = len(self.images) - 1
        self.show()
        return True

    # move by a time difference, to the nearest shot
    def jump(self, seconds: float):
        if self.images is None:
            return

        target = self.images.index[self.index] + pd.Timedelta(seconds=seconds)

        # inside the listed hour: just pick the nearest shot
        if self.images.index[0] <= target <= self.images.index[-1]:
            position = self.images.index.get_indexer([target], method='nearest')[0]
            self.index = int(position)
            self.show()
            return

        # otherwise list the hour of the target time
        found = self.go_to_time(target)
        if found:
            self.show()

    # -------------------------------------------------------------------------
    # display
    # -------------------------------------------------------------------------

    # load the selected shot and draw image and lineouts
    def show(self):
        file_path = self.images.iloc[self.index]
        self.show_file(file_path)

    # load one image file and draw image and lineouts (used by show() and by live mode)
    def show_file(self, file_path: str):
        self.data = lb.load_camera_image_from_file(file_path)

        # first image after Load: fix colour scale and lineout y range, set slider ranges
        if self.image_artist is None:
            self.value_max = float(self.data.max())

            # black (all 0) or broken image: a scale 0 .. 0 or NaN is not drawable, use 0 .. 1
            if not np.isfinite(self.value_max) or self.value_max <= 0:
                self.value_max = 1.0
            self.colorbar_outdated = True
            for lineout in self.lineouts:
                self.reset_lineout_sliders(lineout)

        self.update_lineouts()
        self.fig.canvas.draw_idle()

    # compute both lineouts of the shown image, then draw image (with bands) and lineout plots
    def update_lineouts(self):
        if self.data is None:
            return

        # bands are added as overlays by lb.cross_section; start without old ones
        self.data.attrs['overlays'] = []

        # track peak: move each band centre to the smoothed peak (slider shows it, without redrawing)
        tracking = self.check_track.get_status()[0]
        if tracking:
            peak = smoothed_peak(self.data, TRACK_SMOOTHING_SIGMA_PX)
            self.updating_sliders = True
            for lineout in self.lineouts:
                dim = averaged_dim(lineout['orientation'])
                lineout['slider_position'].set_val(peak[dim])
            self.updating_sliders = False

        for lineout in self.lineouts:
            orientation = lineout['orientation']
            dim = averaged_dim(orientation)
            units = self.data.coords[dim].attrs.get('units', '')

            # band to average over
            position = lineout['slider_position'].val
            width = lineout['slider_width'].val
            start = position - width / 2
            stop = position + width / 2

            # mean over the band (lb.cross_section), along the other dimension;
            # overlay_add=True also stores the band as an overlay on the image
            label = f"lineout {lineout['number']}"
            if dim == 'x':
                profile = lb.cross_section(
                    self.data, method='mean', label=label,
                    overlay_add=True, overlay_label=label, calc_statistics=False,
                    x=(start, stop, units),
                )
            else:
                profile = lb.cross_section(
                    self.data, method='mean', label=label,
                    overlay_add=True, overlay_label=label, calc_statistics=False,
                    y=(start, stop, units),
                )

            # # restyle the band just added: outline in the lineout colour instead of the default red fill
            # overlay = self.data.attrs['overlays'][-1]
            # overlay['rect_style'] = {'edgecolor': lineout['band_color'], 'facecolor': 'none', 'linewidth': 1.2}
            # overlay['label_style']['color'] = lineout['band_color']
            # overlay['label_style']['bbox'] = None

            # plot with a fixed y range, so shots can be compared
            ax_plot = lineout['ax_plot']
            reset_plot_1D_axes(ax_plot)
            title = f"lineout {lineout['number']}: {orientation}, {dim} = {start:.1f} .. {stop:.1f} {units}"
            lb.plot_1D(
                profile,
                plot_style={'color': lineout['line_color']},
                title=title,
                legend_show=False,
                ax=ax_plot,
            )
            ax_plot.set_ylim(0, self.value_max)

            # fit (lb.fit_beam_1D): fit curve plus centre and width as text
            fit_type = lineout['radio_fit'].value_selected
            if fit_type != 'no fit':
                self.draw_fit(profile, ax_plot, fit_type)

        # image with its overlays (lb.plot_2D); 'y' left-right and 'x' bottom-top, as the camera software shows it
        self.ax_image.clear()
        if self.live:
            position_text = 'live'
        else:
            position_text = f'shot {self.index + 1} / {len(self.images)}'
        title = f"{self.data.attrs['label']}\n{position_text}"
        _, plot_object = lb.plot_2D(
            self.data,
            x='y',
            y='x',
            cmap=self.colormap,
            cbar_show=False,
            title=title,
            ax=self.ax_image,
            vmin=0,                     # value_range is ignored on a linear scale (known bug 14), so pass vmin / vmax
            vmax=self.value_max,
        )

        # colour bar only after Load or a colormap change, drawn into its own fixed axes
        if self.colorbar_outdated:
            self.ax_colorbar.clear()
            colorbar = self.fig.colorbar(plot_object, cax=self.ax_colorbar)
            colorbar.set_label(f"{self.data.attrs['long_name']} ({self.data.attrs['units']})")
            self.colorbar_outdated = False
        self.image_artist = plot_object

    # fit one lineout ('gauss' or 'supergauss'), draw the fit and write centre and width into the plot
    def draw_fit(self, profile, ax_plot, fit_type: str):
        # the fit can fail (NaN in the profile, no convergence): show that instead of stopping the player
        try:
            fit = lb.fit_beam_1D(profile, type=fit_type)
        except (RuntimeError, ValueError) as error:
            ax_plot.text(0.98, 0.95, f'fit failed: {error}', transform=ax_plot.transAxes,
                         ha='right', va='top', fontsize=8, color='red')
            return

        # fit curve on top of the lineout
        lb.plot_1D(
            fit,
            plot_style={**lb.STYLE_FIT, 'color': FIT_COLOR},
            legend_show=False,
            ax=ax_plot,
        )

        # centre and width; 'width' means different things for the two models
        results = fit.attrs['fit_results']
        x0 = results['x0']['value']
        width = results['width']['value']
        units = results['x0']['units']
        if fit_type == 'gauss':
            # gauss_1D: 'width' is the 1/e^2 (D4 sigma) diameter
            text = f'$x_0$ = {x0:.1f} {units}\n$D_{{1/e^2}}$ = {width:.1f} {units}'
        else:
            # supergauss_1D: 'width' is the FWHM, 'order' 1 = gaussian, larger = flatter top
            order = results['order']['value']
            text = f'$x_0$ = {x0:.1f} {units}\nFWHM = {width:.1f} {units}\norder = {order:.2f}'
        ax_plot.text(0.98, 0.95, text, transform=ax_plot.transAxes,
                     ha='right', va='top', fontsize=9, color=FIT_COLOR)

    # set position / width slider ranges from the image axis the band moves along
    def reset_lineout_sliders(self, lineout):
        dim = averaged_dim(lineout['orientation'])
        coord = self.data.coords[dim].values
        units = self.data.coords[dim].attrs.get('units', '')

        # pixel step and full span of this axis
        pixel_step = abs(float(coord[1] - coord[0]))
        coord_min = float(coord.min())
        coord_max = float(coord.max())

        # start in the centre, with the start width from LINEOUT_SETTINGS
        position_start = coord[len(coord) // 2]
        width_start = lineout['width_px'] * pixel_step

        # set from code: the slider callbacks must not redraw for every single change
        self.updating_sliders = True
        set_slider_range(lineout['slider_position'], coord_min, coord_max, pixel_step, position_start)
        set_slider_range(lineout['slider_width'], pixel_step, coord_max - coord_min, pixel_step, width_start)
        lineout['slider_position'].label.set_text(f"{lineout['number']}: {dim} [{units}] ")
        self.updating_sliders = False

    # -------------------------------------------------------------------------
    # small helpers
    # -------------------------------------------------------------------------

    # turn the typed camera text into one full camera name, None if that is not possible
    def complete_camera_name(self):
        text = self.box_camera.text.strip()

        # no config: use the text as it is
        if len(self.camera_names) == 0:
            return text

        matches = match_cameras(text, self.camera_names)

        if len(matches) == 0:
            self.set_status(f"no camera in camera_config.json matches '{text}'")
            return None

        if len(matches) > 1:
            self.set_status(f"'{text}' matches several cameras: " + ', '.join(matches[:MAX_MATCHES_SHOWN]))
            return None

        # one match: write the full name into the box (only if it changed, set_val fires on_submit again)
        camera = matches[0]
        if camera != text:
            self.box_camera.set_val(camera)
        return camera

    def stop_playing(self):
        self.playing = False
        self.timer.stop()

    # end live mode; relist=True lists the hour of the last live shot, so stepping back works
    def stop_live(self, relist: bool = True):
        if not self.live:
            return
        self.live = False
        self.live_timer.stop()

        if not relist or self.data is None:
            return

        # continue from the last live shot: put its time in the time box and select it in its hour
        last_time = pd.Timestamp(self.data.attrs['time'])
        self.box_time.set_val(str(last_time))
        found = self.go_to_time(last_time)
        if found:
            self.show()

    # read the jump size from its text box, 10 s if it is not a number
    def jump_seconds(self) -> float:
        try:
            seconds = float(self.box_jump.text.strip())
        except ValueError:
            seconds = 10.0
        return seconds

    def set_status(self, text: str):
        self.status.set_text(text)
        self.fig.canvas.draw_idle()


# give a slider a new range and step, then set its value
def set_slider_range(slider, value_min: float, value_max: float, step: float, value: float):
    slider.valmin = value_min
    slider.valmax = value_max
    slider.valstep = step
    slider.ax.set_xlim(value_min, value_max)
    slider.set_val(value)


# file the error goes to if the player crashes (per user, no write access to the share needed)
ERROR_LOG_PATH = Path.home() / 'AppData' / 'Local' / 'camera_player_error.log'


if __name__ == '__main__':

    import traceback

    # missing full_scale / pixel_size in the camera config would warn on every Load
    warnings.filterwarnings('once', category=UserWarning)

    try:
        player = CameraPlayer()

        # load the default camera, or wait for the user if the config says default_camera null
        if player.start_camera is None:
            player.set_status("type a camera (e.g. '201') and a time ('now' or 2026-10-13 17:00:00), then press Load")
        else:
            player.on_load()

        plt.show()

    # unexpected crash: keep the message readable, it would vanish with the console window otherwise
    except Exception:
        message = traceback.format_exc()
        print(message)

        # write it to a log file, so it can be sent along
        try:
            ERROR_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(ERROR_LOG_PATH, 'a', encoding='utf-8') as file:
                file.write(f'--- {pd.Timestamp.now()} ---\n{message}\n')
            print(f'error written to {ERROR_LOG_PATH}')
        except OSError:
            print('could not write the error log')

        # keep the console window open
        input('press Enter to close')
