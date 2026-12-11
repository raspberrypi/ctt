#!/usr/bin/env python3
#
# SPDX-License-Identifier: BSD-2-Clause
#
# Copyright 2026 Raspberry Pi
#
# Convert tuning file between vc4 <-> pisp formats

import json

import numpy as np
from scipy.ndimage import zoom

from ..platforms import pisp as pisp_mod
from ..platforms import vc4 as vc4_mod
from .json_formatter import pretty_print


def _load_template(platform_mod: object) -> dict:
    config = platform_mod.get_config()
    with open(str(config.default_template)) as f:
        return json.load(f)


# Algorithms that only exist on the pisp platform; dropped when converting to vc4.
_PISP_ONLY_ALGORITHMS = ('rpi.cac', 'rpi.hdr', 'rpi.nn.awb')


def _template_metering_modes(json_template: dict, channel: int) -> dict:
    """Return the template's AGC metering modes for a channel (flat or per-channel layout)."""
    agc = json_template['rpi.agc']
    if 'channels' in agc:
        return agc['channels'][channel]['metering_modes']
    return agc['metering_modes']


def interp_2d(in_ls: np.ndarray, src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
    return zoom(in_ls, (dst_h / src_h, dst_w / src_w), order=1)


def convert_target(in_json: dict, target: str) -> dict:
    grid_size_pisp = pisp_mod.get_config().grid_size
    grid_size_vc4 = vc4_mod.get_config().grid_size
    json_template_pisp = _load_template(pisp_mod)
    json_template_vc4 = _load_template(vc4_mod)

    src_w, src_h = grid_size_pisp if target == 'vc4' else grid_size_vc4
    dst_w, dst_h = grid_size_vc4 if target == 'vc4' else grid_size_pisp
    json_template = json_template_vc4 if target == 'vc4' else json_template_pisp

    alsc = next(algo for algo in in_json['algorithms'] if 'rpi.alsc' in algo)['rpi.alsc']
    for colour in ['calibrations_Cr', 'calibrations_Cb']:
        if colour not in alsc:
            continue
        for temperature in alsc[colour]:
            in_ls = np.reshape(temperature['table'], (src_h, src_w))
            out_ls = interp_2d(in_ls, src_w, src_h, dst_w, dst_h)
            temperature['table'] = np.round(out_ls.flatten(), 3).tolist()

    if 'luminance_lut' in alsc:
        in_ls = np.reshape(alsc['luminance_lut'], (src_h, src_w))
        out_ls = interp_2d(in_ls, src_w, src_h, dst_w, dst_h)
        alsc['luminance_lut'] = np.round(out_ls.flatten(), 3).tolist()

    # Denoise is platform specific and is not derived from calibration images, so
    # take the target's default block in place of the source platform's one.
    src_denoise, dst_denoise = ('rpi.denoise', 'rpi.sdn') if target == 'vc4' else ('rpi.sdn', 'rpi.denoise')
    for i, algo in enumerate(in_json['algorithms']):
        if src_denoise in algo:
            in_json['algorithms'][i] = {dst_denoise: json_template[dst_denoise]}
            break

    agc_algo = next(algo for algo in in_json['algorithms'] if 'rpi.agc' in algo)
    if target == 'vc4' and 'channels' in agc_algo['rpi.agc']:
        # vc4 tunings carry a single, flat AGC configuration: keep the first
        # (normal) channel and drop the rest.
        agc_algo['rpi.agc'] = {k: v for k, v in agc_algo['rpi.agc']['channels'][0].items() if k != 'comment'}
    agc = agc_algo['rpi.agc']
    # The metering weights depend on the platform's statistics grid.
    for i, channel in enumerate(agc.get('channels', [agc])):
        target_agc_metering = _template_metering_modes(json_template, i)
        for mode, v in channel['metering_modes'].items():
            v['weights'] = target_agc_metering[mode]['weights']

    if target == 'pisp':
        for i, algo in enumerate(in_json['algorithms']):
            if list(algo.keys())[0] == 'rpi.hdr':
                in_json['algorithms'][i] = {'rpi.hdr': json_template['rpi.hdr']}
    else:
        in_json['algorithms'] = [
            algo for algo in in_json['algorithms'] if not any(key in _PISP_ONLY_ALGORITHMS for key in algo)
        ]

    return in_json


def convert_v2(in_json: dict, target: str) -> str:
    grid_size_pisp = pisp_mod.get_config().grid_size
    grid_size_vc4 = vc4_mod.get_config().grid_size

    # 'bcm2835' is the tuning file name for the vc4 platform; normalise for internal use
    is_vc4 = target in ('vc4', 'bcm2835')
    file_target = 'bcm2835' if is_vc4 else target
    internal_target = 'vc4' if is_vc4 else target

    if 'version' in in_json and in_json['version'] == 1.0:
        converted = {
            'version': 2.0,
            'target': file_target,
            'algorithms': [{algo: config} for algo, config in in_json.items()],
        }
    else:
        converted = in_json

    current_is_vc4 = converted['target'] in ('vc4', 'bcm2835')
    if current_is_vc4 != is_vc4:
        converted = convert_target(converted, internal_target)
        converted['target'] = file_target

    grid_size = grid_size_vc4[0] if is_vc4 else grid_size_pisp[0]
    return pretty_print(converted, custom_elems={'table': grid_size, 'luminance_lut': grid_size})
