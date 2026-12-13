#!/usr/bin/env python3
import ctypes
import os
import struct
import sys

drm = ctypes.CDLL("libdrm.so.2")

CONNECTOR_TYPES = {10: "DP", 11: "HDMI-A", 12: "HDMI-B", 14: "eDP", 16: "DSI"}


class Connector(ctypes.Structure):
    _fields_ = [
        ("connector_id", ctypes.c_uint32),
        ("encoder_id", ctypes.c_uint32),
        ("connector_type", ctypes.c_uint32),
        ("connector_type_id", ctypes.c_uint32),
        ("connection", ctypes.c_int),
        ("mmWidth", ctypes.c_uint32),
        ("mmHeight", ctypes.c_uint32),
        ("subpixel", ctypes.c_int),
        ("count_modes", ctypes.c_int),
        ("modes", ctypes.c_void_p),
        ("count_props", ctypes.c_int),
        ("props", ctypes.POINTER(ctypes.c_uint32)),
        ("prop_values", ctypes.POINTER(ctypes.c_uint64)),
        ("count_encoders", ctypes.c_int),
        ("encoders", ctypes.POINTER(ctypes.c_uint32)),
    ]


class Resources(ctypes.Structure):
    _fields_ = [
        ("count_fbs", ctypes.c_int),
        ("fbs", ctypes.POINTER(ctypes.c_uint32)),
        ("count_crtcs", ctypes.c_int),
        ("crtcs", ctypes.POINTER(ctypes.c_uint32)),
        ("count_connectors", ctypes.c_int),
        ("connectors", ctypes.POINTER(ctypes.c_uint32)),
        ("count_encoders", ctypes.c_int),
        ("encoders", ctypes.POINTER(ctypes.c_uint32)),
        ("min_width", ctypes.c_uint32),
        ("max_width", ctypes.c_uint32),
        ("min_height", ctypes.c_uint32),
        ("max_height", ctypes.c_uint32),
    ]


class PropertyEnum(ctypes.Structure):
    _fields_ = [("value", ctypes.c_uint64), ("name", ctypes.c_char * 32)]


class Property(ctypes.Structure):
    _fields_ = [
        ("prop_id", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("name", ctypes.c_char * 32),
        ("count_values", ctypes.c_int),
        ("values", ctypes.POINTER(ctypes.c_uint64)),
        ("count_enums", ctypes.c_int),
        ("enums", ctypes.POINTER(PropertyEnum)),
        ("count_blobs", ctypes.c_int),
        ("blob_ids", ctypes.POINTER(ctypes.c_uint32)),
    ]


class Blob(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("length", ctypes.c_uint32),
        ("data", ctypes.c_void_p),
    ]


drm.drmModeGetResources.restype = ctypes.POINTER(Resources)
drm.drmModeGetConnectorCurrent.restype = ctypes.POINTER(Connector)
drm.drmModeGetProperty.restype = ctypes.POINTER(Property)
drm.drmModeGetPropertyBlob.restype = ctypes.POINTER(Blob)

EOTF = {0: "traditional SDR", 1: "traditional HDR", 2: "SMPTE ST 2084 (PQ)", 3: "HLG"}


def decode_hdr_metadata(raw):
    if len(raw) < 30:
        return f"short blob {raw.hex()}"
    metadata_type, eotf, mtype = struct.unpack_from("<IBB", raw, 0)
    prim = struct.unpack_from("<6H", raw, 6)
    white = struct.unpack_from("<2H", raw, 18)
    max_lum, min_lum, max_cll, max_fall = struct.unpack_from("<4H", raw, 22)
    xy = [round(v / 50000, 4) for v in prim]
    return (
        f"eotf={EOTF.get(eotf, eotf)} primaries r=({xy[0]},{xy[1]}) g=({xy[2]},{xy[3]}) "
        f"b=({xy[4]},{xy[5]}) white=({white[0] / 50000:.4f},{white[1] / 50000:.4f}) "
        f"max_display_mastering_luminance={max_lum} nits "
        f"min_display_mastering_luminance={min_lum / 10000:.4f} nits "
        f"max_cll={max_cll} max_fall={max_fall}"
    )


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "/dev/dri/card0"
    want = sys.argv[2] if len(sys.argv) > 2 else None
    fd = os.open(path, os.O_RDONLY)
    res = drm.drmModeGetResources(fd)
    if not res:
        sys.exit(f"{path}: no mode resources")
    r = res.contents
    for i in range(r.count_connectors):
        conn = drm.drmModeGetConnectorCurrent(fd, r.connectors[i])
        if not conn:
            continue
        c = conn.contents
        name = f"{CONNECTOR_TYPES.get(c.connector_type, c.connector_type)}-{c.connector_type_id}"
        if want and name != want:
            drm.drmModeFreeConnector(conn)
            continue
        if c.connection != 1:
            drm.drmModeFreeConnector(conn)
            continue
        print(f"{name}:")
        for p in range(c.count_props):
            prop = drm.drmModeGetProperty(fd, c.props[p])
            if not prop:
                continue
            pr = prop.contents
            pname = pr.name.decode()
            value = c.prop_values[p]
            if pname == "HDR_OUTPUT_METADATA":
                if value == 0:
                    print("  HDR_OUTPUT_METADATA: none (SDR)")
                else:
                    blob = drm.drmModeGetPropertyBlob(fd, ctypes.c_uint32(value))
                    if blob:
                        b = blob.contents
                        raw = ctypes.string_at(b.data, b.length)
                        print(f"  HDR_OUTPUT_METADATA: blob {value}: {decode_hdr_metadata(raw)}")
                        drm.drmModeFreePropertyBlob(blob)
                    else:
                        print(f"  HDR_OUTPUT_METADATA: blob {value} (unreadable)")
            elif pname in ("Colorspace", "max bpc", "Broadcast RGB", "content type", "link-status"):
                label = str(value)
                for e in range(pr.count_enums):
                    if pr.enums[e].value == value:
                        label = pr.enums[e].name.decode()
                print(f"  {pname}: {label}")
            drm.drmModeFreeProperty(prop)
        drm.drmModeFreeConnector(conn)
    drm.drmModeFreeResources(res)
    os.close(fd)


if __name__ == "__main__":
    main()
