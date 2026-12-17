from roman_gdps_optical_model import RomanOpticalModel
import numpy as np
import os

optmod_config = os.getenv("ROMAN_GDPS_OPTICAL_MODEL_CONFIG", None)
if optmod_config is None:
    raise ValueError("ROMAN_GDPS_OPTICAL_MODEL_CONFIG environment variable is not set.")
optmod = RomanOpticalModel(config_file=optmod_config)


def test_foot_slow(xfpa, yfpa, min_pix=0, max_pix=4088, det=1, min_lam_4foot=1.0, max_lam_4foot=1.93):
    """
    Tests if a point in the focal plane is within the detector bounds.

    Parameters
    ----------
    xfpa,yapa : float
        x and y position in the focal plane in degrees
    min_pix,max_pix : int
        the minimum and maximum pixel values for the detector, used to define
        the detector bounds in pixels
    det : int
        the SCA detector number
    min_lam_4foot : float
        the minimum wavelength required to be considered
    max_lam_4foot : float
        the maximum wavelength required to be considered

    Returns
    -------
    1 if the point is within the detector bounds, 0 otherwise
    """
    optmod.wl_grid = np.array([min_lam_4foot, max_lam_4foot])
    test = optmod._get_beam_trace(xfpa, yfpa, det, width=1)
    tracex = test["trace_sca_x"][0]
    tracey = test["trace_sca_y"][0]
    if np.min(tracex) >= min_pix and np.max(tracex) < max_pix and np.min(tracey) >= min_pix and np.max(tracey) < max_pix:
        return 1
    else:
        return 0


def test_foot(xfpa, yfpa, min_pix=0, max_pix=4088, det=1, min_lam_4foot=1.0, max_lam_4foot=1.93):
    """
    Tests if a point in the focal plane is within the detector bounds.

    Parameters
    ----------
    xfpa, yfpa : float or array-like
        x and y positions in the focal plane in degrees. Inputs are broadcast
        to a common shape.
    min_pix,max_pix : int
        the minimum and maximum pixel values for the detector, used to define
        the detector bounds in pixels
    det : int
        the SCA detector number
    min_lam_4foot : float
        the minimum wavelength required to be considered
    max_lam_4foot : float
        the maximum wavelength required to be considered

    Returns
    -------
    bool or ndarray of bool
        Whether both wavelength endpoints lie within the detector bounds.
        Scalar inputs return a bool; otherwise the result has the broadcast
        shape of the inputs.
    """
    optmod.wl_grid = np.array([min_lam_4foot, max_lam_4foot])
    x, y = np.broadcast_arrays(np.asarray(xfpa), np.asarray(yfpa))
    result = np.zeros(x.size, dtype=bool)
    indices = np.flatnonzero(np.isfinite(x.ravel()) & np.isfinite(y.ravel()))

    if indices.size:
        xsca, ysca = optmod.coords.convert_fpa_to_sca(x.ravel()[indices], y.ravel()[indices], sca=det)
        valid = np.isfinite(xsca) & np.isfinite(ysca)
        indices = indices[valid]
        xsca, ysca = xsca[valid], ysca[valid]

    if indices.size:
        # Match the width=1 reference position used by _get_beam_trace.
        xref, yref = optmod.coords.convert_sca_to_fpa(xsca, ysca, sca=det)
        legacy = not hasattr(optmod, "_eval_beam_coeff")
        if legacy:
            from roman_gdps_optical_model.optical_model_utils import transform_wl

            # Older models form quadratic-size matrices for array inputs.
            polyval2d = np.polynomial.polynomial.polyval2d
            coeffs = optmod.beam_coeffs["1"]
            xmpa = polyval2d(xref, yref, coeffs["X_ij"])
            ympa = polyval2d(xref, yref, coeffs["Y_ij"])
            if optmod.old_format:
                xcoeff, ycoeff = xmpa * optmod.coords.plate_scale, ympa * optmod.coords.plate_scale
            else:
                xcoeff, ycoeff = xref, yref
            crv = polyval2d(xcoeff, ycoeff, np.moveaxis(coeffs["C_ijk"], 0, -1))
            ids = polyval2d(xcoeff, ycoeff, np.moveaxis(coeffs["D_ijk"], 0, -1))
        else:
            xmpa, ympa = optmod.get_map_coords(xref, yref)
            crv, ids = optmod.get_trace_coeffs(xref, yref)

        for wavelength in optmod.wl_grid:
            if legacy:
                wl = transform_wl(np.array([wavelength]), optmod.wl_reference, optmod.wl_transform.lower())
                w = wl[:, np.newaxis] ** np.arange(optmod.dimen_ids["i"])
                dy = np.einsum("yi,ix->yx", w, ids)
                powers = dy[:, :, np.newaxis] ** np.arange(optmod.dimen_crv["i"])
                dx = np.einsum("yxi,ix->yx", powers, crv)
                if optmod.old_format:
                    dx, dy = dx / optmod.coords.plate_scale, dy / optmod.coords.plate_scale
            else:
                dx, dy = optmod._eval_beam_coeff(crv, ids, wl=np.array([wavelength]))
            tracex, tracey = optmod.coords.convert_mpa_to_sca(xmpa + dx[0], ympa + dy[0], sca=det)
            valid = (tracex >= min_pix) & (tracex < max_pix) & (tracey >= min_pix) & (tracey < max_pix)
            indices = indices[valid]
            if not indices.size:
                break
            xmpa, ympa = xmpa[valid], ympa[valid]
            crv, ids = crv[:, valid], ids[:, valid]
        result[indices] = True

    result = result.reshape(x.shape)
    return bool(result) if result.ndim == 0 else result
