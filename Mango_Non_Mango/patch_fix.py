"""Run this on the workstation to apply the tile-edge gap fix."""

filepath = "/media/vassarml/HDD/Praneeth/Praneeth-Vassar/Mango_Non_Mango/run_pipelinev2_patchfix.py"

OLD = """    for k in todo:
        r0, r1, c0, c1 = rc[k]
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, h), min(c1, w)
        if r1 <= r0 or c1 <= c0:
            continue
        if arr is not None:
            a = arr[:, r0:r1, c0:c1]
        else:
            a = src.read(window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32)
            if src.nodata is not None and not np.isnan(src.nodata):
                a[a == src.nodata] = np.nan
        F[k] = np.nanmean(a.reshape(a.shape[0], -1), axis=1)
    bad = np.isnan(F).any(axis=1) | ~F.any(axis=1)"""

NEW = """    for k in todo:
        # retry with expanding pad (0 -> 1 -> 2 px) to bridge tile-edge gaps
        for pad in (0, 1, 2):
            r0, r1, c0, c1 = rc[k]
            r0, c0 = max(r0 - pad, 0), max(c0 - pad, 0)
            r1, c1 = min(r1 + pad, h), min(c1 + pad, w)
            if r1 <= r0 or c1 <= c0:
                continue
            if arr is not None:
                a = arr[:, r0:r1, c0:c1]
            else:
                a = src.read(window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32)
                if src.nodata is not None and not np.isnan(src.nodata):
                    a[a == src.nodata] = np.nan
            v = np.nanmean(a.reshape(a.shape[0], -1), axis=1)
            if not np.isnan(v).any() and v.any():
                F[k] = v
                break   # valid result found – no need to expand further
    bad = np.isnan(F).any(axis=1) | ~F.any(axis=1)"""

with open(filepath) as f:
    content = f.read()

if "for pad in (0, 1, 2):" in content:
    print("Already patched — nothing to do.")
elif OLD in content:
    content = content.replace(OLD, NEW)
    with open(filepath, "w") as f:
        f.write(content)
    print("Patch applied successfully.")
else:
    print("Pattern not found — check the file manually.")
