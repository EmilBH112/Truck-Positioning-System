import socket
import threading
import time
import matplotlib.pyplot as plt
import numpy as np
from queue import Queue
from collections import deque
import matplotlib.cm as cm
import sys

IP = "192.168.0.70"
PORT = 2111

GROUND_Y_TOL        = 40
INTRUSION_THRESH    = 20
TRAILER_MIN_HEIGHT  = 140        
TRAILER_MAX_HEIGHT  = 160      
TRAILER_Y_TOL       = 50
MIN_RADIUS_THRESHOLD = 300
MIDPOINT_OFFSET     = 785
TRAILER_END_OFFSET  = 1400
SMOOTH_WINDOW       = 2
LOADED_TRAILER_HEIGHT = 380
LOADED_X_DIST_THRESHOLD = 300
CARGO_X_EXCLUSION = 400
CARGO_MARGIN = 300               
ZONE_WIDTH = 100              
DEV_THRESH = 20             
LOADED_MID_OFFSET = 620           
LOADED_END_OFFSET = 1240          
VEL_WINDOW_SIZE = 10            # how many past frames
MOVING_WINDOW = 220


def send_command(sock, command_str):
    msg = f"\x02{command_str}\x03"
    sock.sendall(msg.encode())

def parse_lidar_header(data):
    """
    Given a complete LIDAR telegram (bytes with STX/ETX),
    returns a dict with either:
      - an 'ack' header for sEA messages, or
      - the full scan-data header for sSN messages,
    and prints each field:value line by line.
    """
    # quick framing sanity check
    if not data or data[0] != 0x02 or data[-1] != 0x03:
        raise ValueError("Not a full telegram (bad STX/ETX)")
    text   = data[1:-1].decode("ascii", "ignore")
    fields = text.split(" ")

    cmd = fields[0]
    # --- 1) Acknowledgement telegram (only 3 fields) ---
    if cmd == "sEA":
        if len(fields) != 3:
            raise ValueError(f"Unexpected ack telegram length: {len(fields)}")
        header = {
            "cmd_type":    fields[0],       # "sEA"
            "telegram_id": fields[1],       # "LMDscandata"
            "mode":        int(fields[2]),  # 0 or 1
        }
        # print and return
        for k, v in header.items():
            print(f"{k}: {v}")
        return header

    # --- 2) Full scan-data telegram (must start with sSN) ---
    if cmd != "sSN":
        raise ValueError(f"Unknown command type: {cmd}")
    if len(fields) < 26:
        raise ValueError(f"Unexpected scan telegram length: {len(fields)}")

    header = {
        "cmd_type":           fields[0],                     # "sSN"
        "telegram_id":        fields[1],                     # "LMDscandata"
        "version_number":     int(fields[2], 16),
        "device_number":      int(fields[3], 16),
        "serial_number":      int(fields[4], 16),
        "device_status":      int(fields[5], 16),
        "status_info":        int(fields[6], 16),
        "telegram_counter":   int(fields[7], 16),
        "scan_counter":       int(fields[8], 16),
        "time_since_startup": int(fields[9], 16),
        "time_of_transmit":   int(fields[10], 16),
        "Srart_angle":        int(fields[23], 16) / 10000.0,
        "Angle_step":         int(fields[24], 16) / 10000.0,
        "npts":               int(fields[25], 16),
    }

    # print each field on its own line
    for key, val in header.items():
        print(f"{key}: {val}")

    return header

def parse_lidar_scan(data, step=1):
    """Parse a single LIDAR data telegram into a list of (angle, distance) points."""
    try:
        if data[0] != 0x02 or data[-1] != 0x03:
            return []
        text = data[1:-1].decode("ascii", "ignore")
        fields = text.split(" ")
        if len(fields) < 26:
            return []
        a0 = int(fields[23], 16) / 10000.0
        da = int(fields[24], 16) / 10000.0
        npts = int(fields[25], 16)
        if 26 + npts > len(fields):
            return []
        dists = [int(fields[i], 16) for i in range(26, 26 + npts)]
        points = [(a0 + i * da, dists[i]) for i in range(0, npts, step)]
        return points
    except Exception as e:
        print(f"Parse error: {e}")
        return []

def classify_trailer_state(
    x: np.ndarray,
    y: np.ndarray,
    x_start: float,
    x_mid: float,
    x_trailer_end: float,
    y_floor: float,
    x_cabin: float = None,
    # hidden history of raw labels:
    _hist: deque = deque(maxlen=MOVING_WINDOW)
) -> str:
    """
    Frame‐by‐frame + multi‐frame smoothing in one function.
    Returns the smoothed state label.
    """
    # --- raw, single‐frame logic ---
    y_above = y - y_floor
    mask = (y_above > LOADED_TRAILER_HEIGHT)
    if x_cabin is not None:
        mask &= (x < x_cabin - CARGO_X_EXCLUSION)
    cargo = mask & (np.hypot(x, y) > MIN_RADIUS_THRESHOLD)

    if not np.any(cargo):
        raw = "Unloaded"
    else:
        back = cargo & (x >= x_start) & (x <= x_mid - CARGO_MARGIN)
        front  = cargo & (x >= x_mid + CARGO_MARGIN) & (x <= x_trailer_end)
        f, b = np.any(front), np.any(back)
        if f and not b:
            raw = "Front Loaded"
        elif b and not f:
            raw = "Back Loaded"
        else:
            # both sides → XL or 2‐container
            raw = "Loaded (XL)"
            mid_zone = cargo & (x > x_mid - ZONE_WIDTH) & (x < x_mid + ZONE_WIDTH)
            y_mid = y[mid_zone]
            if y_mid.size and np.any(y_mid < (y_mid.max() - DEV_THRESH)):
                raw = "Loaded (2 Containers)"

    # --- smoothing ---
    _hist.append(raw)
    smoothed = max(set(_hist), key=lambda s: _hist.count(s))
    return smoothed

def receiver_thread(sock, data_queue):
    """Receive LIDAR data, queue it, and every 1000 recv/parse loops print the avg loop time."""
    buf = b""
    total_time = 0.0
    count = 0

    try:
        while True:
            start = time.perf_counter()

            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
            # Extract all complete telegrams out of the buffer
            while True:
                s = buf.find(b'\x02')
                e = buf.find(b'\x03', s + 1)
                if s < 0 or e < 0:
                    break
                telegram = buf[s:e+1]
                data_queue.put(telegram)
                buf = buf[e+1:]

            # End timing for this iteration
            elapsed = time.perf_counter() - start
            total_time += elapsed
            count = count+1

            # Print average every 1000 iterations
            if count % 1000 == 0:
                average = total_time / count
                print(f"Average Reciver thread, single loop time for the past {count} loops was: {average:.6f}s", flush=True)
                total_time = 0
                count = 0
    except Exception as e:
        print(f"Receiver error: {e}", flush=True)

def main():
    plt.ion()
    fig, ax = plt.subplots(figsize=(10, 8), dpi=120)
    subscan_artists = []
    cmap = cm.get_cmap('hsv', 4)
    color_cycle = [cmap(i) for i in range(4)]
    scan_colors = {}
    _next_color_idx = 0

    scatter = ax.scatter([], [], s=1, c='blue', marker='s')
    midzone_scatter = ax.scatter([], [], s=5, c='yellow', marker='s')
    ground_line, = ax.plot([], [], c='green', linewidth=1)
    trailer_line, = ax.plot([], [], c='orange', linewidth=1)
    trailer_mid_marker, = ax.plot([], [], 'go', markersize=6, markeredgewidth=2)
    trailer_end_marker, = ax.plot([], [], 'gx', markersize=6, markeredgewidth=2)
    cabin_marker, = ax.plot([], [], 'rx', markersize=6, markeredgewidth=2)
    cargo_line, = ax.plot([], [], c='red', linewidth=1)
    cargo_mid_marker, = ax.plot([], [], 'ro', markersize=6, markeredgewidth=1)
    cargo_line_front, = ax.plot([], [], c='red', linewidth=1)
    cargo_line_back, = ax.plot([], [], c='red', linewidth=1)

    ax.set_xlim(500, -3000)
    ax.set_ylim(-2000, 0)
    ax.set_aspect('equal')
    ax.grid(True)

    velocity_text = ax.text(0.05, 0.95, '', transform=ax.transAxes, fontsize=12,
                             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
    velocity_arrow = None
    velocity_label = None
    midpoint_label = None
    trailer_bed_label = None
    cabin_label = None
    cargo_front_label = None
    cargo_back_label = None
    cargo_label = None
    trailer_state_text = None
    target_marker = None
    target_label = None
    # keep track of the first angle of each scan we see
    seen_start_angles = set()
    MAX_INTERLACE = 4   


    prev_time = None
    prev_x_start = None
    prev_x_cabin = None

    x_start_hist = deque(maxlen=VEL_WINDOW_SIZE)
    t_hist = deque(maxlen=VEL_WINDOW_SIZE)

    block_time = 0.0
    block_count = 0

    data_queue = Queue()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect((IP, PORT))
        send_command(s, "sEN LMDscandata 1")
        time.sleep(0.1)
        threading.Thread(target=receiver_thread, args=(s, data_queue), daemon=True).start()

        try:
            while True:
                while not data_queue.empty():
                    start = time.perf_counter()

                    telegram = data_queue.get()
                    hdr = parse_lidar_header(telegram)
                    if hdr["cmd_type"] == "sEA":
                        # just the ack – you can log that mode here
                        print("Data streaming mode is now", hdr["mode"])
                        continue

                    # otherwise you have a full sSN header:
                    pts = parse_lidar_scan(telegram, step=1)

                    if not pts:
                        continue

                    angles = np.array([p[0] for p in pts])
                    rads   = np.radians(angles)
                    dist   = np.array([p[1] for p in pts])
                    # Cartesian coords 
                    x      = -dist * np.cos(rads)
                    y      = -dist * np.sin(rads)
                    

                    # ——— auto‑interlace detection & persistent plotting ———
                    start_ang = round(float(angles[0]), 3)
                    seen_start_angles.add(start_ang)

                    # number of distinct starting angles = number of interlaced sub‑scans
                    interlace = min(len(seen_start_angles), MAX_INTERLACE)
                    print(f"Interlace mode: {interlace}×")


                    # display interlace mode
                    print(f"Interlace mode: {interlace}×")

                    # if mode changed, clear old artists + legend
                    if len(subscan_artists) != interlace:
                        for art in subscan_artists:
                            art.remove()
                        subscan_artists.clear()
                        old_leg = ax.get_legend()
                        if old_leg:
                            old_leg.remove()

                    # plot or update each phase, showing all its angles
                    for phase in range(interlace):
                        idxs      = slice(phase, None, interlace)
                        xi, yi    = x[idxs], y[idxs]
                        ai        = angles[idxs]
                        start_ang = ai[0]
                        end_ang   = ai[-1]
                        angles_str = ", ".join(f"{a:.3f}" for a in ai)

                        # stable color per quantized start angle
                        angle_key = round(start_ang, 3)
                        if angle_key not in scan_colors:
                            scan_colors[angle_key] = color_cycle[_next_color_idx % len(color_cycle)]
                            _next_color_idx += 1
                        col = scan_colors[angle_key]

                        print(
                            f"Phase {phase+1}/{interlace}: "
                            f"start={start_ang:.3f}°, end={end_ang:.3f}°; "
                            f"angles=[{angles_str}]"
                        )

                        label = f"{start_ang:.3f}°–{end_ang:.3f}°"
                        if phase >= len(subscan_artists):
                            art = ax.scatter(
                                xi, yi,
                                color=[col],
                                marker='.',
                                label=label
                            )
                            subscan_artists.append(art)
                        else:
                            art = subscan_artists[phase]
                            art.set_offsets(np.c_[xi, yi])
                            art.set_color([col])
                            art.set_label(label)

                    ax.legend(loc='upper right')
                    # ————————————————————————————————————————————————

                    idx90    = np.argmin(np.abs(angles - 90.0))
                    y90      = y[idx90]
                    tol_mask = np.abs(y - y90) <= GROUND_Y_TOL
                    floor_idxs = np.where(tol_mask)[0]
                    y_floor  = np.mean(y[floor_idxs]) if floor_idxs.size > 0 else np.nan

                    non_floor_idxs = np.where((~tol_mask) & (np.hypot(x, y) > MIN_RADIUS_THRESHOLD))[0]
                    valid_idxs = np.where((~tol_mask) & ((y - y_floor) >= TRAILER_MIN_HEIGHT) 
                                           & ((y - y_floor) <= TRAILER_MAX_HEIGHT))[0]

                    current_time = time.time()

                    if non_floor_idxs.size > 0:
                        first_trailer_idx = non_floor_idxs[0]
                        last_cabin_idx = non_floor_idxs[-1]
                        x_start = x[first_trailer_idx]
                        y_start = y[first_trailer_idx]

                        x_cabin_tmp = x[last_cabin_idx] if last_cabin_idx is not None else None
                        # Remove old marker/label if they exist
                        if target_marker:
                            target_marker.remove()
                        if target_label:
                            target_label.remove()

                        # Plot updated target at -1150, ground level
                        target_marker, = ax.plot([-1150], [y_floor], 'yo', markersize=6)
                        target_label = ax.text(-1150, y_floor, "Target Position", color='yellow', fontsize=10, ha='right', va='bottom')

                        mid_offset = LOADED_MID_OFFSET
                        x_mid = x_start + mid_offset

                        y_above_ground = y - y_floor
                        mask_loaded = y_above_ground > LOADED_TRAILER_HEIGHT
                        if x_cabin_tmp is not None:
                            mask_loaded &= (x < x_cabin_tmp - CARGO_X_EXCLUSION)

                        x_loaded = x[mask_loaded]
                        x_span = 0.0
                        if x_loaded.size > 0:
                            x_rel = np.sort(x_loaded - x_start)
                            x_span = x_rel[-1] - x_rel[0] if x_rel.size > 0 else 0.0
                        is_loaded = (x_span >= LOADED_X_DIST_THRESHOLD)

                        if is_loaded:
                            zone_half_width = ZONE_WIDTH // 2
                            mid_zone_mask = (x >= x_mid - zone_half_width) & (x <= x_mid + zone_half_width)
                            mid_zone_points = mid_zone_mask & mask_loaded

                            x_midzone = x[mid_zone_points]
                            y_midzone = y[mid_zone_points]
                            midzone_scatter.set_offsets(np.c_[x_midzone, y_midzone])
                        else:
                            midzone_scatter.set_offsets(np.empty((0, 2)))

                    else:
                        trailer_mid_marker.set_data([], [])
                        trailer_end_marker.set_data([], [])
                        midzone_scatter.set_offsets(np.empty((0, 2)))

                         # Determine trailer state using classify_trailer_state
                    if first_trailer_idx is not None:
                        x_start = x[first_trailer_idx]
                        y_start = y[first_trailer_idx]
                        x_cabin_tmp = x[last_cabin_idx] if last_cabin_idx is not None else None
                        if last_cabin_idx is not None:
                            x_cabin_tmp = x[last_cabin_idx]
                            # Compute absolute mid and end positions for classification
                        abs_mid = x_start + MIDPOINT_OFFSET
                        abs_end = x_start + TRAILER_END_OFFSET
                        trailer_state = classify_trailer_state(
                            x, y, x_start, abs_mid, abs_end, y_floor, x_cabin_tmp
                        )
                         # Use loaded offsets for any state other than 'Unloaded and frot loaded'
                        if trailer_state in ["Loaded (XL)", "Loaded (2 Containers)", "Back Loaded"]:
                            mid_offset = LOADED_MID_OFFSET
                            end_offset = LOADED_END_OFFSET
                        else:
                            mid_offset = MIDPOINT_OFFSET
                            end_offset = TRAILER_END_OFFSET
                             # Update mid marker
                        x_mid = x_start + mid_offset
                        y_mid = y_floor if not np.isnan(y_floor) else y_start
                        trailer_mid_marker.set_data([x_mid], [y_mid])
                        
                        x_trailer_end = x_start + end_offset
                        y_trailer_end = y_start
                        trailer_end_marker.set_data([x_trailer_end], [y_trailer_end])
                         
                        if midpoint_label:
                            midpoint_label.remove()
                        midpoint_label = ax.text(x_mid, y_mid + 100, "Trailer Mid Point", 
                                                 color='green', fontsize=10, ha='center')
                       
                        y_above_ground = y - y_floor
                        mask_loaded = y_above_ground > LOADED_TRAILER_HEIGHT
                        if x_cabin_tmp is not None:
                            mask_loaded &= (x < x_cabin_tmp - CARGO_X_EXCLUSION)
                        x_loaded = x[mask_loaded]
                        x_span = 0.0
                        if x_loaded.size > 0:
                            x_rel = np.sort(x_loaded - x_start)
                            x_span = x_rel[-1] - x_rel[0] if x_rel.size > 0 else 0.0
                        is_loaded = (x_span >= LOADED_X_DIST_THRESHOLD)

                        if is_loaded:
                            cargo_mask = mask_loaded & (np.hypot(x, y) > MIN_RADIUS_THRESHOLD)
                            cargo_x = x[cargo_mask]
                            cargo_y = y[cargo_mask]
                            if cargo_x.size > 0:
                                xmin = cargo_x.min()
                                xmax = cargo_x.max()
                                ymax = cargo_y.max()

                                if trailer_state == "Loaded (2 Containers)":
                                    # Split red cargo line
                                    front_mask = (cargo_x < x_mid)
                                    back_mask = (cargo_x >= x_mid)

                                    # Clear label
                                    if cargo_label:
                                        cargo_label.remove()
                                        cargo_label = None

                                    if np.any(front_mask):
                                        fx = cargo_x[front_mask]
                                        fy = cargo_y[front_mask]
                                        fxmin, fxmax = fx.min(), fx.max()
                                        fymax = fy.max()
                                        cargo_line_front.set_data([fxmin, fxmax], [fymax, fymax])
                                    else:
                                        cargo_line_front.set_data([], [])

                                    if np.any(back_mask):
                                        bx = cargo_x[back_mask]
                                        by = cargo_y[back_mask]
                                        bxmin, bxmax = bx.min(), bx.max()
                                        bymax = by.max()
                                        cargo_line_back.set_data([bxmin, bxmax], [bymax, bymax])
                                    else:
                                        cargo_line_back.set_data([], [])

                                    cargo_line.set_data([], [])  # Clear the original full cargo line

                                    # Midpoints and labels
                                    mids_x = []
                                    mids_y = []
                                    if cargo_front_label:
                                        cargo_front_label.remove()
                                        cargo_front_label = None
                                    if cargo_back_label:
                                        cargo_back_label.remove()
                                        cargo_back_label = None

                                    for i, mask in enumerate([front_mask, back_mask]):
                                        if np.any(mask):
                                            cx = cargo_x[mask]
                                            cy = cargo_y[mask]
                                            mid_x = np.median(cx)
                                            mid_y = np.median(cy)
                                            mids_x.append(mid_x)
                                            mids_y.append(mid_y)
                                            label_text = "Back Container" if i == 0 else "Front Container"
                                            if i == 0:
                                                if cargo_front_label:
                                                    cargo_front_label.remove()
                                                cargo_front_label = ax.text(mid_x, mid_y + 50, label_text, color='Red', fontsize=9, ha='center')
                                            else:
                                                if cargo_back_label:
                                                    cargo_back_label.remove()
                                                cargo_back_label = ax.text(mid_x, mid_y + 50, label_text, color='Red', fontsize=9, ha='center')


                                    cargo_mid_marker.set_data(mids_x, mids_y)

                                else:
                                    # Fallback to single line and label
                                    cargo_line.set_data([xmin, xmax], [ymax, ymax])
                                    if cargo_label:
                                        cargo_label.remove()
                                    cargo_label = ax.text((xmin + xmax) / 2, ymax + 50, "Cargo Container", color='red', fontsize=10, ha='center')

                                    # Remove 2-container labels if present
                                    if cargo_front_label:
                                        cargo_front_label.remove()
                                        cargo_front_label = None
                                    if cargo_back_label:
                                        cargo_back_label.remove()
                                        cargo_back_label = None

                                    cargo_mid_x = (xmin + xmax) / 2
                                    cargo_mask_pts = (x >= xmin) & (x <= xmax)
                                    if np.any(cargo_mask_pts):
                                        cargo_mid_y = np.median(y[cargo_mask_pts])
                                        cargo_mid_marker.set_data([cargo_mid_x], [cargo_mid_y])
                                    else:
                                        cargo_mid_marker.set_data([], [])
                            else:
                                cargo_line.set_data([], [])
                                if cargo_label:
                                    cargo_label.remove()
                                    cargo_label = None
                                if cargo_front_label:
                                    cargo_front_label.remove()
                                    cargo_front_label = None
                                if cargo_back_label:
                                    cargo_back_label.remove()
                                    cargo_back_label = None
                                cargo_mid_marker.set_data([], [])

                        else:
                            cargo_line.set_data([], [])
                            if cargo_label:
                                cargo_label.remove()
                                cargo_label = None
                            cargo_mid_marker.set_data([], [])

                        if trailer_state_text:
                            trailer_state_text.remove()
                        trailer_state_text = ax.text(0.5, 0.92, f"Trailer State: {trailer_state}",
                                                     transform=ax.transAxes, fontsize=12,
                                                     verticalalignment='top', horizontalalignment='center',
                                                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
                    else:
                        trailer_mid_marker.set_data([], [])
                        trailer_end_marker.set_data([], [])
                        if midpoint_label:
                            midpoint_label.remove()
                            midpoint_label = None
                        cargo_line.set_data([], [])
                        if cargo_label:
                            cargo_label.remove()
                            cargo_label = None
                        if trailer_state_text:
                            trailer_state_text.remove()
                            trailer_state_text = None

                    if last_cabin_idx is not None:
                        x_cabin = x[last_cabin_idx]
                        y_cabin = y[last_cabin_idx]
                        cabin_marker.set_data([x_cabin], [y_cabin])
                        if cabin_label:
                            cabin_label.remove()
                        cabin_label = ax.text(x_cabin, y_cabin + 100, "Cabin", color='red', fontsize=10, ha='center')

                        x_start_hist.append(x_start)
                        t_hist.append(current_time)

                        vx = None
                        if len(t_hist) >= 3:
                            m, _ = np.polyfit(t_hist, x_start_hist, 1)
                            vx = m

                        if vx is not None:
                            vx_cm = vx / 10.0
                            velocity_text.set_text(f"V: {vx_cm:.1f} cm/s")
                            if velocity_arrow:
                                velocity_arrow.remove()
                            if velocity_label:
                                velocity_label.remove()
                            velocity_arrow = ax.annotate('', xy=(x_start + vx*0.1, y_start), xytext=(x_start, y_start),
                                                         arrowprops=dict(arrowstyle='->', color='red', linewidth=2))
                            velocity_label = ax.text(x_start + vx*0.05, y_start + 50, 'V', color='red', fontsize=12)
                        else:
                            velocity_text.set_text("Velocity: ---")

                        prev_time = current_time
                        prev_x_start = x_start
                        prev_x_cabin = x_cabin
                    else:
                        cabin_marker.set_data([], [])
                        if cabin_label:
                            cabin_label.remove()
                            cabin_label = None
                        velocity_text.set_text("Velocity: ---")
                        if velocity_arrow:
                            velocity_arrow.remove()
                            velocity_arrow = None
                        if velocity_label:
                            velocity_label.remove()
                            velocity_label = None
                        prev_time = None
                        prev_x_start = None
                        prev_x_cabin = None
                        x_start_hist.clear()
                        t_hist.clear()

                    if valid_idxs.size > 0:
                        # Limit to points not under the cabin
                        if prev_x_cabin is not None:
                            cabin_limit_mask = x < (prev_x_cabin - CARGO_X_EXCLUSION)
                            valid_idxs = valid_idxs[cabin_limit_mask[valid_idxs]]

                        if valid_idxs.size > 0:
                            heights = y[valid_idxs] - y_floor
                            max_h = np.max(heights)
                            band_mask = (
                                (np.abs((y - y_floor) - max_h) <= TRAILER_Y_TOL) &
                                ((y - y_floor) >= TRAILER_MIN_HEIGHT)
                            )
                            band_idxs = np.where(band_mask)[0]
                            y_trailer_bed = np.mean(y[band_idxs]) if band_idxs.size > 0 else y[valid_idxs[0]]
                        else:
                            y_trailer_bed = None
                    else:
                        y_trailer_bed = None


                    scatter.set_offsets(np.c_[x, y])
                    x_min, x_max = ax.get_xlim()
                    ground_line.set_data([x_min, x_max], [y_floor, y_floor])
                    if y_trailer_bed is not None:
                        trailer_line.set_data([x_min, x_max], [y_trailer_bed, y_trailer_bed])
                        if trailer_bed_label:
                            trailer_bed_label.remove()
                        trailer_bed_label = ax.text(x_min + 100, y_trailer_bed + 50, "Trailer Bed", color='orange', fontsize=10)
                        trailer_txt = f"Trailer bed @ {y_trailer_bed:.1f} mm"
                    else:
                        trailer_line.set_data([], [])
                        if trailer_bed_label:
                            trailer_bed_label.remove()
                            trailer_bed_label = None
                        trailer_txt = "No trailer bed detected"

                    ax.set_title(f"Floor @ {y_floor:.1f} mm    {trailer_txt}")
                    plt.pause(0.001)

                    elapsed = time.perf_counter() - start
                    block_time += elapsed
                    block_count += 1
                    if block_count >= 1000:
                        avg = block_time / block_count
                        print(f"Average Main, single loop time for the past {block_count} loops was = {avg:.6f}s", flush=True)
                        print("Trailer Mid Point on Xaxis", x_mid)
                        block_time = 0.0
                        block_count = 0

                plt.pause(0.001)
        except KeyboardInterrupt:
            send_command(s, "sEN LMDscandata 0")
            print("Shutting down gracefully.")



if __name__ == "__main__":
    main()

