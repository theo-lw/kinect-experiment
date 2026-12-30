"""
Native library loading and USB reset helpers for the Xbox 360 Kinect driver.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import time
from typing import Sequence

from .constants import (
    KINECT_USB_CAMERA_PRODUCT_IDS,
    KINECT_USB_VENDOR_ID,
    LIBUSB_CANDIDATE_PATHS,
    LIBUSB_NAME,
    USB_RESET_SETTLE_SEC,
)


def _load_library(library_name: str, candidate_paths: Sequence[str]) -> ctypes.CDLL:
    """Load a native shared library from explicit candidate paths or system search paths.

    Args:
        library_name: Base library name passed to ``ctypes.util.find_library`` as fallback.
        candidate_paths: Ordered filesystem paths checked before querying the system linker.

    Returns:
        Loaded ``ctypes.CDLL`` handle for the library.

    Raises:
        RuntimeError: If the shared library cannot be located in candidate or system paths.
    """
    for library_path in candidate_paths:
        if os.path.exists(library_path):
            return ctypes.CDLL(library_path)
    system_library_path = ctypes.util.find_library(library_name)
    if system_library_path:
        return ctypes.CDLL(system_library_path)
    raise RuntimeError(f"Could not find native library '{library_name}'. Install via: brew install libfreenect")


def reset_kinect_usb_camera() -> bool:
    """Reset the Xbox NUI Camera USB interface via libusb to ensure a clean transfer state.

    Enumerates connected USB devices looking for Microsoft Kinect camera vendor/product
    IDs, issues a USB device reset when found, and sleeps briefly to allow re-enumeration.

    Returns:
        ``True`` if at least one matching Kinect camera device was successfully reset,
        otherwise ``False``.
    """
    try:
        libusb = _load_library(LIBUSB_NAME, LIBUSB_CANDIDATE_PATHS)
        libusb.libusb_get_device_list.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
        ]
        libusb.libusb_get_device_list.restype = ctypes.c_ssize_t
        libusb.libusb_get_device_descriptor.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        libusb.libusb_open.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        libusb.libusb_reset_device.argtypes = [ctypes.c_void_p]
        libusb.libusb_close.argtypes = [ctypes.c_void_p]
        libusb.libusb_free_device_list.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        libusb.libusb_exit.argtypes = [ctypes.c_void_p]

        class UsbDeviceDescriptor(ctypes.Structure):
            """Ctypes layout matching ``struct libusb_device_descriptor``."""

            _fields_ = [
                ("bLength", ctypes.c_uint8),
                ("bDescriptorType", ctypes.c_uint8),
                ("bcdUSB", ctypes.c_uint16),
                ("bDeviceClass", ctypes.c_uint8),
                ("bDeviceSubClass", ctypes.c_uint8),
                ("bDeviceProtocol", ctypes.c_uint8),
                ("bMaxPacketSize0", ctypes.c_uint8),
                ("idVendor", ctypes.c_uint16),
                ("idProduct", ctypes.c_uint16),
                ("bcdDevice", ctypes.c_uint16),
                ("iManufacturer", ctypes.c_uint8),
                ("iProduct", ctypes.c_uint8),
                ("iSerialNumber", ctypes.c_uint8),
                ("bNumConfigurations", ctypes.c_uint8),
            ]

        usb_context = ctypes.c_void_p()
        if libusb.libusb_init(ctypes.byref(usb_context)) != 0:
            return False
        device_list = ctypes.POINTER(ctypes.c_void_p)()
        device_count = libusb.libusb_get_device_list(usb_context, ctypes.byref(device_list))
        reset_succeeded = False
        for device_idx in range(max(0, device_count)):
            descriptor = UsbDeviceDescriptor()
            if libusb.libusb_get_device_descriptor(device_list[device_idx], ctypes.byref(descriptor)) == 0:
                if (
                    descriptor.idVendor == KINECT_USB_VENDOR_ID
                    and descriptor.idProduct in KINECT_USB_CAMERA_PRODUCT_IDS
                ):
                    device_handle = ctypes.c_void_p()
                    if libusb.libusb_open(device_list[device_idx], ctypes.byref(device_handle)) == 0:
                        reset_succeeded = libusb.libusb_reset_device(device_handle) == 0
                        libusb.libusb_close(device_handle)
        if device_count >= 0:
            libusb.libusb_free_device_list(device_list, 1)
        libusb.libusb_exit(usb_context)
        if reset_succeeded:
            time.sleep(USB_RESET_SETTLE_SEC)
        return reset_succeeded
    except Exception:
        return False
