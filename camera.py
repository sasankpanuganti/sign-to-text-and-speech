def open_camera():
    import platform
    is_windows = platform.system().lower() == "windows"

    backend = cv2.CAP_DSHOW if is_windows else cv2.CAP_ANY

    print("Opening camera at index 0...")

    cap = cv2.VideoCapture(0, backend)  # USE ONLY INDEX 0

    if cap.isOpened():
        ret, frame = cap.read()
        if ret and frame is not None:
            print("✔ Camera opened successfully at index 0")
            return cap
        else:
            print("⚠ Camera opened but failed to read a frame!")
            cap.release()

    print("❌ ERROR: Could not open camera at index 0")
    return None
