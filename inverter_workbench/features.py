"""Sensor-only feature extraction.

Only quantities an operator can measure are used, so a "flat top" can never be
explained by the label we are trying to predict.
"""

FEATURE_DIM = 6

# Feature vector layout (all normalized to O(1)):
#   0: bias
#   1: irradiance (kW/m2 equivalent, i.e. W/m2 / 1000)
#   2: temperature deviation from 25 C, scaled by 10 C
#   3: irradiance * temperature deviation
#   4: irradiance^2
#   5: temperature deviation^2


def features_from_sensors(irradiance_wm2, temperature_c):
    irr = irradiance_wm2 / 1000.0
    dt = (temperature_c - 25.0) / 10.0
    return (1.0, irr, dt, irr * dt, irr * irr, dt * dt)


def features(point):
    return features_from_sensors(point["irradiance_wm2"], point["temperature_c"])
