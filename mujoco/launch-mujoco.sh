#!/usr/bin/env bash
set -e

if /usr/bin/python3 - <<'PY'
import gi

gi.require_version("Gdk", "3.0")
gi.require_version("GdkX11", "3.0")
gi.require_version("Wnck", "3.0")
from gi.repository import Gdk, GdkX11, Wnck

Wnck.set_client_type(Wnck.ClientType.PAGER)
screen = Wnck.Screen.get_default()
if screen is not None:
    screen.force_update()
    for window in screen.get_windows():
        if window.get_class_group_name() == "MuJoCo":
            timestamp = GdkX11.x11_get_server_time(Gdk.get_default_root_window())
            workspace = window.get_workspace()
            if workspace is not None and workspace != screen.get_active_workspace():
                workspace.activate(timestamp)
            window.activate(timestamp)
            Gdk.Display.get_default().sync()
            raise SystemExit(0)
raise SystemExit(1)
PY
then
    exit 0
fi

workspace_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
grid_map_prefix="$workspace_dir/.ros-deps/opt/ros/humble"
source /opt/ros/humble/setup.bash
export LD_LIBRARY_PATH="$grid_map_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export AMENT_PREFIX_PATH="$grid_map_prefix${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
export ROS_LOCALHOST_ONLY=1

cd -- "$workspace_dir/sim_mujoco-x86-v1.0.0-20260522/bin"
exec ./start_sim.sh <<< 0 >> mujoco-launch.log 2>&1
