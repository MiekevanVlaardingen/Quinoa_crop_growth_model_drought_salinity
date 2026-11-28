# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 12:47:34 2026

@author: vlaar009
"""

# -*- coding: utf-8 -*-
"""
=======================

Authors:
    Mieke van Vlaardingen
    Robert van Loo
    Wageningen University & Research, The Netherlands

Associated PhD thesis:
    Drought and salinity responses of quinoa: a search for genes and trait that matter
    General Discussion

Model description
-----------------
This script presents a crop growth model based on the principles
of LINTUL (Light INTerception and UtiLisation), extended with soil
water and salt balances.

The model simulates crop growth, development, biomass partitioning,
leaf area development, transpiration, soil evaporation and changes
in soil water potential throughout the growing season.

Contrasting water-use strategies are simulated by varying the
sensitivity of crop growth and transpiration to soil water potential
through a response factor (F). Higher F-values represent more
conservative water-use strategies and are associated with a later
onset of leaf senescence.

The purpose of these simulations is to explore how the benefits of
contrasting water-use strategies depend on rainfall availability
and soil salinity.

Simulation scenarios
--------------------
    Seasonal rainfall:       250 and 450 mm
    Rainfall interval:       7 days
    End of rainfall period:  80 days after sowing
    Initial soil NaCl:       0, 150 and 300 mM
    Response factor (F):     0.2 to 1.4
    Simulation duration:     120 days
    Integration time step:   1 day

Software
---------------------
    Python
    NumPy
    Matplotlib (version 3.7 or higher)

All model parameters, initial conditions and environmental
scenarios are defined within this script. No external input
files are needed


References
----------
The model is based on the following concepts:

- LINTUL: crop growth based on intercepted photosynthetically
  active radiation and radiation-use efficiency.

- Van Genuchten (1980): relationship between soil water content
  and soil matric potential.

- Allen et al. (1998): estimation of  evapotranspiration
  using a simplified implementation of the FAO-56 Penman-Monteith
  equation.

- Van 't Hoff equation: calculation of the osmotic component
  of soil water potential from soil NaCl concentration.

The interpretation of the results from this model are described in the General Discussion
"""

import numpy as np
import matplotlib.pyplot as plt

from dataclasses import dataclass
from pathlib import Path

@dataclass
class ModelOutput:
    DOY: np.ndarray
    W: np.ndarray
    FW: np.ndarray

    Wl: np.ndarray
    Wl_dead: np.ndarray
    Wr: np.ndarray
    Ws: np.ndarray
    W_veg: np.ndarray
    Wg: np.ndarray
    W_acc: np.ndarray

    LAI: np.ndarray
    DVS: np.ndarray

    Water_plant: np.ndarray
    Water_grain: np.ndarray
    Water_wl_dead: np.ndarray
    Water_live_veg: np.ndarray

    Water_soil: np.ndarray
    Cum_water_drainage: np.ndarray
    Cum_tr_crop: np.ndarray
    Cum_evap: np.ndarray
    Cum_rain: np.ndarray

    Salt_plant: np.ndarray
    Salt_wl_dead: np.ndarray
    Salt_veg: np.ndarray
    Salt_soil: np.ndarray
    Salt_drained: np.ndarray

    Salt_uptake: np.ndarray
    Salt_excluded:np.ndarray

    Balance_salt: np.ndarray
    Balance_water: np.ndarray
    Balance_DM: np.ndarray
    Rain: np.ndarray
    Stress_F: np.ndarray
    WP_soil: np.ndarray

# constants; do not re-assign!
R_MPa = 0.008314 # MPa L mol-1 K-1 gas constant = R * 1e-3

def fao56_et0(
    Rs,         # incoming shortwave radiation (MJ m-2 d-1)
    Tair,       # air temperature (degC)
    VPD,        # vapor pressure deficit (kPa)
    u2,         # wind speed at 2 m (m s-1)
    Patm,       # atmospheric pressure (kPa)
    albedo=0.23,
    Rnl_frac=0.25,
):
    """
    Daily FAO56 reference evapotranspiration (mm d-1).

    Parameters
    ----------
    Rs       : Incoming shortwave radiation (MJ m-2 d-1)
    Tair     : Mean air temperature (degC)
    VPD      : Vapor pressure deficit (kPa)
    u2       : Wind speed at 2 m (m s-1)
    Patm     : Atmospheric pressure (kPa)
    albedo   : Surface albedo (default 0.23 for reference crop)
    Rnl_frac : Approximation for longwave losses: Rnl = Rnl_frac * Rns

    Returns
    -------
    ET0 : Reference evapotranspiration (mm d-1)

    All inputs and outputs can be either a scalar(float) or array of floats
    """

    # saturation vapour pressure (kPa)
    es = 0.6108 * np.exp(17.27 * Tair / (Tair + 237.3))
    # actual vapour pressure (kPa)
    # slope saturation vapour pressure curve (kPa °C-1)
    Delta = 4098 * es / (Tair + 237.3)**2
    # psychrometric constant (kPa °C-1)
    gamma = 0.000665 * Patm
    # net shortwave radiation
    Rns = (1.0 - albedo) * Rs
    # approximate net longwave radiation
    Rnl = Rnl_frac * Rns
    # net radiation
    Rn = Rns - Rnl
    # soil heat flux for daily timestep
    G = 0.0

    A = 0.408 * Delta * (Rn - G)
    B = gamma * (900.0 / (Tair + 273.0)) * u2 * VPD
    C = Delta + gamma * (1.0 + 0.34 * u2)
    ET0 = (A + B) / C

    return np.maximum(0.0, ET0)

def rainfall(t, P=20.0, Int_rain=20.0, kappa=100.0, delta_t=1.0):
    N = int(round(Int_rain / delta_t))
    norm = np.sum( np.exp( kappa * np.cos(2 * np.pi * np.arange(N) * delta_t / Int_rain )))
    return (P * np.exp(kappa * np.cos(2 * np.pi * t / Int_rain)) / norm)

def calculate_water_potential_form_pf(pF):
    psi = np.power(10, pF) # cm
    return psi

def calculate_soil_moisture_content(pF, alpha, n, theta_r, theta_s):
    psi = calculate_water_potential_form_pf(pF)
    soil_moisture_content = theta_r + (theta_s - theta_r) / np.power(1 + (np.power(alpha * psi, n)), 1 - 1 / n)
    return soil_moisture_content

def theta_to_pf(theta, theta_r, theta_s, alpha, n):
    m = 1.0 - 1.0 / n

    eps = 1e-12
    Se = eps + (1.0 - 2.0*eps)*( (theta - theta_r)/(theta_s - theta_r) )
    h = ((Se**(-1.0/m) - 1.0)**(1.0/n)) / alpha
    return np.log10(h)

def stressF(x, xl, xh, k=20):
    """
    Smooth approximation of a clipped linear ramp
    Uses a softplus approach

    xl : lower threshold
    xh : upper threshold
    k  : corner sharpness
    """
    F = (np.logaddexp(0, k*(x-xl)) - np.logaddexp(0, k*(x-xh)) ) / (k*(xh-xl))

    return F

# Main

# delta_t for Euler integration: 1 day
delta_t = 1 # in days (d)

# weather, soil, plant parameters
# weather

I0 = 10  # daily incident PAR (MJ m-2 d-1)

# soil parameters

# extinction coefficient for evaporation
k_e = 0.5 # close to extinction coefficient for light on cloudy day (100 % diffuse)
Soil_depth = 0.6 # m
Soil_volume = Soil_depth * 1000 # soil_depth * 1 m2 * 1000 = (volume of 1 m2 soil surface = m3/m2) * 1000 L/m3 = L/m2

# fine sandy soil with 5 % OM
theta_r = 0.04      # residual water content [-]
theta_s = 0.60       # saturated water content [-]
alpha   = 0.071      # cm^-1
n       = 1.5     # -

theta_fc = calculate_soil_moisture_content(
    pF=2.0,
    alpha=alpha,
    n=n,
    theta_r=theta_r,
    theta_s=theta_s
)

theta_wilt = calculate_soil_moisture_content(
    pF=4.2,
    alpha=alpha,
    n=n,
    theta_r=theta_r,
    theta_s=theta_s
)

theta_crit = 0.15 

pF_crit = theta_to_pf(theta_crit, theta_r, theta_s, alpha, n)
pF_wilt = theta_to_pf(theta_wilt, theta_r, theta_s, alpha, n)
WP_crit0 = -9.807*1e-5 * (10**pF_crit) # MPa
WP_wilt = -9.807*1e-5 * (10**pF_wilt)  # MPa

# crop parameters
Max_NaCl = 0.0 # mM or mmol/L in plant water
SLA_dead = 300e-4 # m2/g
SLA_new = 250e-4 # m2/g
RUE = 2.5 # g/MJ PAR
LWR0 = 0.5 # fraction of biomass accumulation
RWR0 = 0.25
SWR0 = 0.25
GWR0 = 0.0
k = 0.8 # extinction coefficient
m = 0.015 # d-1, relative maintenance respiration
ml = 1.0/40.0 # d-1, relative leaf mortality
DM_perc = 20.0 # % of fresh weight
DM_perc_g = 90.0 # % dry matter in grain and in dead leaves

# initial values
W0 = 0.5 # g/m2
FW0 = W0*100/DM_perc  # g m-2
Wl0 = LWR0 * W0  # g m-2
Wr0 = RWR0 * W0
Ws0 = SWR0 * W0
Wg0 = GWR0 * W0
Wl_dead0 = 0.0  # g m-2
LAI0 = Wl0 * SLA_new # ha leaf area / ha soil area

Salt_plant0 = 0.0  # mmol NaCl m-2
Salt_wl_dead0 = 0.0
Salt_veg0 = 0.0
Salt_drained0 = 0.0

Salt_uptake0 = 0.0
Salt_excluded0 = 0.0

Water_plant0 = 1e-3 * W0*(100-DM_perc)/DM_perc # L m-2, includes water in dead leaves and grain
Water_grain0 = 0.0
Water_wl_dead0 = 0.0
Water_live_veg0 = 1e-3 * ( (100 - DM_perc) * (Wl0 + Wr0 + Ws0) / DM_perc
    + (100 - DM_perc_g) * Wg0 + (100 - DM_perc_g) * Wl_dead0 /DM_perc_g
    )

Water_uptake_crop0 = 0.0

DVS0 = 0.0 # development stage: 0=emergence (sowing = -1), 1=flowering, 2=maturity

# soil states
# amount and fraction: initial soil water content
SW0 = 100.0 # L/m2
SWC0 = SW0/Soil_volume # fraction of soil volume
Water_soil0 = SW0

Cum_tr_crop0 = 0.0
Cum_evap0 = 0.0
Cum_rain0 = 0.0
Cum_water_drainage0 = 0.0

pF0 = theta_to_pf(SWC0, theta_r, theta_s, alpha, n)

def run_season(F0, Rain, Int_rain, Salt_conc_soil0=0.0):
    """Simulate 120 days for a response factor, rainfall (mm),
    rainfall interval (days), and initial soil NaCl (mM).
    """
    Salt_soil0 = Salt_conc_soil0 * SW0
    # Initialise plant biomass states (g m-2).

    LWR = LWR0
    RWR = RWR0
    SWR = SWR0
    GWR = GWR0

    W=W0
    FW=FW0
    Wl=Wl0
    LAI=LAI0

    Wl_dead = Wl_dead0
    Wr = Wr0
    Ws = Ws0

    W_veg = Wr + Ws + Wl

    Wg = Wg0
    W_acc = W0

    # water balance states
    Water_soil = Water_soil0
    Water_plant = Water_plant0
    Water_grain = Water_grain0
    Water_wl_dead = Water_wl_dead0
    Water_live_veg = Water_live_veg0

    Water_uptake_crop = Water_uptake_crop0

    Cum_tr_crop = Cum_tr_crop0
    Cum_evap = Cum_evap0
    Cum_rain = Cum_rain0
    Cum_water_drainage = Cum_water_drainage0

    Salt_plant = Salt_plant0
    Salt_wl_dead = Salt_wl_dead0
    Salt_veg = Salt_veg0
    Salt_drained = Salt_drained0

    Salt_uptake = Salt_uptake0
    Salt_excluded = Salt_excluded0

    DVS = DVS0

    # initialize soil states
    Water_soil = SW0 # L/m2
    SWC = SWC0

    Salt_soil = Salt_conc_soil0 * SW0 # mmol NaCl/m2
    Salt_conc_soil = Salt_soil/Water_soil

    VPD = 1.5 # kPa, set as a constant for now, can be derived from weather data/greenhouse climate data
    T = 20.0 # degrees C, set as a constant for now, can be derived from weather data/greenhouse climate data
    Tair = T # mean air temperature in NPEC in exp150: 15 C night, 27 C day (16 h)
    # soil and leaf temperatures usually higher than Tair
    Tsoil = Tair + 2.0 * np.exp(-0.5*LAI)

    Tk = Tsoil + 273.15 # degree K
    i = 2 # number of ions the NaCl molecule dissocates in

    WP_salinity = -Salt_conc_soil * i * R_MPa * Tk * 1e-3 # MPa, psi_s = -iRT*C
    pF_matrix = theta_to_pf(SWC, theta_r, theta_s, alpha, n)
    WP_soil = -9.807*1e-5 * (10**pF_matrix) + WP_salinity # MPa

    # at WP_crit, stress_F should be 1.0 for soil with [NaCl] = 0

    # effect of sensitivity is on WP_crit: higher F is higher WP_crit
    # so earlier reduction of crop transpiration

    if DVS < 1: F = F0
    else:  F = 0.8

    WP_crit_F = WP_wilt + (WP_crit0 - WP_wilt) * F
    corrF = 1/stressF(WP_crit_F, WP_wilt, WP_crit_F,k=20)
    stress_F = corrF*stressF(WP_soil, WP_wilt, WP_crit_F,k=20)

    # start simulations
    DOY0 = 91 # April 1, day of sowing
    DOY = DOY0

    Patm = 101.4 # kPa
    u2 = 2.0 # m/s

    DOY_list = []
    W_list =  []
    FW_list = []

    Wl_list =  []
    Wl_dead_list =  []
    Wr_list =  []
    Ws_list =  []
    W_veg_list = []

    Wg_list =  []

    W_acc_list = []
    LAI_list =  []
    DVS_list =  []
    Water_plant_list =  []
    Water_grain_list = []
    Water_wl_dead_list = []
    Water_live_veg_list = []

    Water_uptake_crop_list = []

    Water_soil_list =  []
    Cum_water_drainage_list = []
    Cum_tr_crop_list = []
    Cum_evap_list = []
    Cum_rain_list = []
    Salt_plant_list =  []
    Salt_wl_dead_list = []
    Salt_veg_list = []
    Salt_soil_list =  []
    Salt_drained_list = []

    Salt_uptake_list = []
    Salt_excluded_list = []

    Balance_salt_list = []
    Balance_water_list = []
    Balance_DM_list = []
    Rain_list = []
    Stress_F_list = []
    WP_soil_list = []

    DOY_list.append(DOY)
    W_list.append(W)
    FW_list.append(FW)
    Wl_list.append(Wl)
    Wl_dead_list.append(Wl_dead)
    Wr_list.append(Wr)
    Ws_list.append(Ws)
    Wg_list.append(Wg)
    W_acc_list.append(W_acc)
    LAI_list.append(LAI)
    DVS_list.append(DVS)
    Water_plant_list.append(Water_plant)
    Water_live_veg_list.append(Water_live_veg)
    Water_wl_dead_list.append(Water_wl_dead)
    Water_grain_list.append(Water_grain)

    Water_uptake_crop_list.append(Water_uptake_crop)

    Water_soil_list.append(Water_soil)
    Cum_water_drainage_list.append(Cum_water_drainage)
    Cum_tr_crop_list.append(Cum_tr_crop)
    Cum_evap_list.append(Cum_evap)
    Cum_rain_list.append(Cum_rain)

    Salt_plant_list.append(Salt_plant)
    Salt_wl_dead_list.append(Salt_wl_dead)
    Salt_veg_list.append(Salt_veg)
    Salt_soil_list.append(Salt_soil)
    Salt_drained_list.append(Salt_drained)

    Salt_uptake_list.append(Salt_uptake)
    Salt_excluded_list.append(Salt_excluded)

    Balance_salt_list.append(0.0)
    Balance_water_list.append(0.0)
    Balance_DM_list.append(0.0)
    Rain_list.append(0)

    Stress_F_list.append(stress_F)
    WP_soil_list.append(WP_soil)

    # last_rain possible on DAS = last_rain days (t=last_rain)
    last_rain = 80.0
    rain_period = last_rain
    number_rainy_days = rain_period//Int_rain
    seasonal_rainfall = Rain
    P = seasonal_rainfall/number_rainy_days
    for t in range (0,120):
        Rglob = 2*I0

        Tair = T
        # soil and leaf temperatures usually higher than Tair
        Tsoil = Tair + 2.0 * np.exp(-0.5*LAI)

        Tk = Tsoil + 273.15 # degree K
        i = 2 # number of ions the NaCl molecule dissocates in

        Salt_conc_soil = Salt_soil/(Water_soil + 1e-9)
        WP_salinity = -Salt_conc_soil * i * R_MPa * Tk * 1e-3 # MPa, psi_s = -iRT*C

        SWC = Water_soil/Soil_volume
        pF_matrix = theta_to_pf(SWC, theta_r, theta_s, alpha, n)
        WP_soil = -9.807*1e-5 * (10**pF_matrix) + WP_salinity # MPa

        # at WP_crit, stress_F should be 1.0 for soil with [NaCl] = 0

        # higher F: higher WP_crit --> saver
        corrF = 1/stressF(WP_crit_F, WP_wilt, WP_crit_F,k=20)
        stress_F = corrF*stressF(WP_soil, WP_wilt, WP_crit_F,k=20)

        ET0 = fao56_et0(Rglob, T, VPD, u2, Patm)

        ETP = ET0  # mm d-1

        EP = 2 # potential soil evaporation in mm/d with LAI=0
        Evap_pot = EP * np.exp(-k_e * LAI)
        Tr_crop_pot = (ETP - Evap_pot)
        Tr_crop_act = stress_F * Tr_crop_pot
        Evap_act = stress_F * Evap_pot

        # salt concentration (NaCl) in plant parts in water part
        Salt_conc_veg = Salt_veg/(Water_live_veg + 1e-9)

        # rates

        # plant state rates

        if DVS > 1.0: GWR = 1.0; LWR = 0.0; SWR = 0.0; RWR = 0.0
        else: GWR = 0.0

        # F-dependent onset of leaf senescence:
        # Keep the original leaf mortality rate once senescence begins.
        senescence_start_das = 60.0 + 10.0 * (F0 - 0.2)
        D = ml * Wl if t >= senescence_start_das - 1e-9 else 0.0

        # rate of new biomass generation
        G = stress_F*I0*RUE*(1-np.exp(-k*LAI)) # g/m2/d
        # rate of biomass loss through maintenance respiration
        M =  m*(W-Wg) # g/m2/d

        # net new biomass generation before senescence
        # to be distributed over root, stem, leaf, grain
        dW_net = G - M # g/m2/d
        dW_net_pos = max(dW_net,0)

        # net biomass change after senescence substracted
        dW = max(-W/delta_t, G - M - D) # g/m2

        # new leaf growth
        new_leaf_growth = dW_net*LWR # g/m2

        # stem and root growth
        dWr = max(-Wr/delta_t, dW_net*RWR + (-dW_net_pos + dW_net) * RWR0)
        dWs = max(-Ws/delta_t, dW_net*SWR + (-dW_net_pos + dW_net) * SWR0)

        # net leaf biomass change
        dWl = max(new_leaf_growth
                  -D + (-dW_net_pos + dW_net) * LWR0
                  ,
                  -Wl/delta_t)

        dW_veg = dWr + dWs + dWl

        # accumulation of dead leaf
        # if leaf grow at rate < new_leaf_growth
        # there was senescece of leaves
        # minus new_leaf_growth; suppose no net increase of DM leaf
        # then all new_leaf_growth is balanced by increase in senesced leavs

        dWl_dead = new_leaf_growth - dWl

        # DM% of grain = 90 %; put in parameter section
        DM_perc_g = 90 # % dry matter in grain
        dWg = GWR * dW_net_pos

        dW = dWg + dW_veg

        # dW_acc can be negative if G < M
        dW_acc = dW + dWl_dead

        # mass balance Dry Matter
        dDry_matter_parts = dWr + dWs + dWl + dWg + dWl_dead # g/m2/d

        dFW_veg =  dW_veg * 100.0/DM_perc # g/m2/d
        dFW_g =  dWg * 100.0 /DM_perc_g # Water_grain + DM_grain; 1 ml H2O = 1 g H2O # g/m2/d
        dFW_Wl_dead = dWl_dead * 100.0/DM_perc_g # g/m2/d

        # increase of LAI due to new leaf growth
        LAI_growth = new_leaf_growth * SLA_new # m2/m2/d
        # loss of LAI due to leaf senescence, not limited by current amount of LAI
        LAI_loss = D * SLA_dead
        dLAI = max(LAI_growth-LAI_loss, -LAI/delta_t) #
        # the net relative mortality of leaves is ml, but of leaf area is ml * (SLA_dead/SLA_canopy)
        # SLA_canopy <> SLA_new !!!

        # dead leaf = 90 % DM (use DM_perc_g)
        # water in dead leaf is considered part of the total plant weight
        dFW = dFW_veg + dFW_g + dFW_Wl_dead # g/m2/d

        dWater_plant = 1e-3* dFW - 1e-3* (dWl + dWr + dWs + dWg + dWl_dead) # L/m2/d = kg/m2/d = mm/d
        dWater_grain = 1e-3 * dWg * (100- DM_perc_g) / DM_perc_g # L/m2/d = kg/m2/d = mm/d
        dWater_wl_dead = 1e-3* dWl_dead * (100 - DM_perc_g) / DM_perc_g # L/m2/d = mm/d

        # live veg always has DM_perc % DM
        # if water lost by senescing leaves, this has to be subtracted
        dWater_live_veg = 1e-3 * (dWl + dWr + dWs) * (100-DM_perc)/DM_perc # L/m2/d

        daily_rain = rainfall(DOY,
                              P=P,
                              Int_rain=Int_rain,
                              kappa=100.0,
                              delta_t=1.0) # L/m2/d

        if (t > last_rain): daily_rain = 0.0

        # all rain that "overflows" the field capacity is drained to lower layers
        daily_water_drainage = max(Water_soil + daily_rain - theta_fc*Soil_volume,0) # L/m2/d

        dWater_uptake_crop1 = Tr_crop_act + dWater_plant # L/m2/d

        dWater_soil1 = -(dWater_uptake_crop1 + Evap_act
                         - daily_rain + daily_water_drainage) # L/m2/d

        dWater_soil = max(-Water_soil/delta_t, dWater_soil1) # L/m2/d
        reduction_ET = dWater_soil - dWater_soil1 # L/m2/d

        # in case water soil to zero within 1 delta_t
        # ET has to be reduced to keep balance
        fr_transpiration_crop = Tr_crop_act/(Tr_crop_act+Evap_act)
        ET_act = Tr_crop_act + Evap_act - reduction_ET
        Tr_crop_act = ET_act * fr_transpiration_crop
        Evap_act = ET_act * (1 - fr_transpiration_crop)

        dWater_uptake_crop = Tr_crop_act + dWater_plant

        dSalt_wl_dead = Salt_conc_veg * dWl_dead * 1e-3* (100-DM_perc)/DM_perc
        dSalt_uptake = Salt_conc_soil * dWater_uptake_crop # mmol/L * (kg=L)/m2/d = mmol/m2/d

        # Salt_excess: mmol/m2/d
        # Salt_conc_soil: mmol/L
        # dWater_uptake_crop: kg/m2/d = mm/d
        # Water_live_veg * Salt_conc_plant/delta_t: kg/m2 * mmol/L = kg/m2/d (= L/m2/d) * mmol/L = mmol/m2/d
        # Water_live_veg * Max_NaCl: mmol/m2/d

        max_salt_veg_uptake_rate = max(0,
            Water_live_veg * (Max_NaCl - Salt_conc_veg)/delta_t
            )

        dSalt_uptake_net = min(dSalt_uptake,
                               max_salt_veg_uptake_rate)
        dSalt_excluded = dSalt_uptake - dSalt_uptake_net

        dSalt_plant = dSalt_uptake - dSalt_excluded
        dSalt_veg = dSalt_plant - dSalt_wl_dead

        dSalt_drained = daily_water_drainage * Salt_conc_soil
        dSalt_soil = - dSalt_plant - dSalt_drained

        # development

        # TSUM_F flowering/start seed filling in degree C days
        TSUM_F = 1200

        # TSUM_M is TSUM from start seed filling to physiological maturity
        TSUM_M = 1000

        if DVS < 1.0:  DVR = (T/TSUM_F) / delta_t
        else: DVR = (T/TSUM_M) / delta_t

        # integrate to new state values
        W = W + dW

        Wl = Wl + dWl
        Wl_dead = Wl_dead + dWl_dead

        Wr = Wr + dWr
        Ws = Ws + dWs

        Wg = Wg + dWg

        W_veg = W_veg + dW_veg
        W_acc = W_acc + dW_acc

        FW = FW + dFW

        LAI = LAI + dLAI

        Salt_plant = Salt_plant + dSalt_plant
        Salt_wl_dead = Salt_wl_dead + dSalt_wl_dead
        Salt_veg = Salt_veg + dSalt_veg

        Water_plant = Water_plant + dWater_plant
        Water_grain = Water_grain + dWater_grain
        Water_wl_dead = Water_wl_dead + dWater_wl_dead
        Water_live_veg = Water_live_veg + dWater_live_veg
        Water_uptake_crop = Water_uptake_crop + dWater_uptake_crop

        Water_soil = Water_soil + dWater_soil
        Cum_water_drainage = Cum_water_drainage + daily_water_drainage
        Cum_tr_crop = Cum_tr_crop + Tr_crop_act
        Cum_evap = Cum_evap + Evap_act
        Cum_rain = Cum_rain + daily_rain

        Salt_soil = Salt_soil + dSalt_soil
        Salt_drained = Salt_drained + dSalt_drained

        Salt_uptake = Salt_uptake + dSalt_uptake
        Salt_excluded = Salt_excluded + dSalt_excluded

        Salt_conc_soil = Salt_soil/Soil_volume

        DVS = DVS + DVR

        DOY = DOY + 1.0 * delta_t

        daily_water_balance = (
                 dWater_soil
                 -daily_rain
                 + daily_water_drainage
                 +dWater_plant
                 +Tr_crop_act
                 +Evap_act
                 )

        Balance_water = (
            Water_soil - Water_soil0
            + (Water_plant - Water_plant0)
            + Cum_water_drainage
            + Cum_tr_crop
            + Cum_evap
            - Cum_rain
            )

        Balance_DM = dW_acc - dDry_matter_parts

        Balance_salt = (Salt_soil0 + Salt_plant0 + Salt_drained0
                      - Salt_soil  - Salt_plant  - Salt_drained)

        DOY_list.append(DOY)
        W_list.append(W)
        FW_list.append(FW)

        Wl_list.append(Wl)
        Wl_dead_list.append(Wl_dead)
        Wr_list.append(Wr)
        Ws_list.append(Ws)
        W_veg_list.append(W_veg)
        Wg_list.append(Wg)
        W_acc_list.append(W_acc)
        LAI_list.append(LAI)
        DVS_list.append(DVS)
        Water_plant_list.append(Water_plant)

        Water_grain_list.append(Water_grain)
        Water_wl_dead_list.append(Water_wl_dead)
        Water_live_veg_list.append (Water_live_veg)

        Water_uptake_crop_list.append(Water_uptake_crop)

        Water_soil_list.append(Water_soil)
        Cum_water_drainage_list.append(Cum_water_drainage)

        Cum_tr_crop_list.append(Cum_tr_crop)
        Cum_evap_list.append(Cum_evap)
        Cum_rain_list.append(Cum_rain)

        Salt_plant_list.append(Salt_plant)
        Salt_wl_dead_list.append(Salt_wl_dead)
        Salt_veg_list.append(Salt_veg)

        Salt_soil_list.append(Salt_soil)
        Salt_drained_list.append(Salt_drained)

        Salt_uptake_list.append(Salt_uptake)
        Salt_excluded_list.append(Salt_excluded)

        Balance_salt_list.append(Balance_salt)
        Balance_water_list.append(Balance_water)
        Balance_DM_list.append(Balance_DM)
        Rain_list.append(daily_rain)

        Stress_F_list.append(stress_F)
        WP_soil_list.append(WP_soil)

    DOY_arr = np.array(DOY_list, dtype=float)
    W_arr = np.array(W_list, dtype=float)
    FW_arr = np.array(FW_list, dtype=float)

    Wl_arr = np.array(Wl_list, dtype=float)
    Wl_dead_arr = np.array(Wl_dead_list, dtype=float)
    Wr_arr = np.array(Wr_list, dtype=float)
    Ws_arr = np.array(Ws_list, dtype=float)
    W_veg_arr = np.array(W_veg_list, dtype=float)
    Wg_arr = np.array(Wg_list, dtype=float)
    W_acc_arr = np.array(W_acc_list, dtype=float)

    LAI_arr = np.array(LAI_list, dtype=float)
    DVS_arr = np.array(DVS_list, dtype=float)

    Water_plant_arr = np.array(Water_plant_list, dtype=float)
    Water_grain_arr = np.array(Water_grain_list, dtype=float)
    Water_wl_dead_arr = np.array(Water_wl_dead_list, dtype=float)
    Water_live_veg_arr = np.array(Water_live_veg_list, dtype=float)

    Water_soil_arr = np.array(Water_soil_list, dtype=float)
    Cum_water_drainage_arr = np.array(Cum_water_drainage_list, dtype=float)
    Cum_tr_crop_arr = np.array(Cum_tr_crop_list, dtype=float)
    Cum_evap_arr = np.array(Cum_evap_list, dtype=float)
    Cum_rain_arr = np.array(Cum_rain_list, dtype=float)

    Salt_plant_arr = np.array(Salt_plant_list, dtype=float)
    Salt_wl_dead_arr = np.array(Salt_wl_dead_list, dtype=float)
    Salt_veg_arr = np.array(Salt_veg_list, dtype=float)

    Salt_soil_arr = np.array(Salt_soil_list, dtype=float)
    Salt_drained_arr = np.array(Salt_drained_list, dtype=float)

    Salt_uptake_arr = np.array(Salt_uptake_list, dtype=float)
    Salt_excluded_arr = np.array(Salt_excluded_list, dtype=float)

    Balance_salt_arr = np.array(Balance_salt_list, dtype=float)
    Balance_water_arr = np.array(Balance_water_list, dtype=float)
    Balance_DM_arr = np.array(Balance_DM_list, dtype=float)
    Rain_arr = np.array(Rain_list, dtype=float)
    Stress_F_arr = np.array(Stress_F_list, dtype=float)
    WP_soil_arr = np.array(WP_soil_list, dtype=float)

    return ModelOutput(
    DOY=DOY_arr,
    W=W_arr,
    FW=FW_arr,

    Wl=Wl_arr,
    Wl_dead=Wl_dead_arr,
    Wr=Wr_arr,
    Ws=Ws_arr,
    W_veg=W_veg_arr,
    Wg=Wg_arr,
    W_acc=W_acc_arr,

    LAI=LAI_arr,
    DVS=DVS_arr,

    Water_plant=Water_plant_arr,
    Water_grain=Water_grain_arr,
    Water_wl_dead=Water_wl_dead_arr,
    Water_live_veg=Water_live_veg_arr,

    Water_soil=Water_soil_arr,
    Cum_water_drainage=Cum_water_drainage_arr,
    Cum_tr_crop=Cum_tr_crop_arr,
    Cum_evap=Cum_evap_arr,
    Cum_rain=Cum_rain_arr,

    Salt_plant=Salt_plant_arr,
    Salt_wl_dead=Salt_wl_dead_arr,
    Salt_veg = Salt_veg_arr,
    Salt_soil=Salt_soil_arr,
    Salt_drained=Salt_drained_arr,

    Salt_uptake=Salt_uptake_arr,
    Salt_excluded=Salt_excluded_arr,

    Balance_salt=Balance_salt_arr,
    Balance_water=Balance_water_arr,
    Balance_DM=Balance_DM_arr,
    Rain=Rain_arr,
    Stress_F=Stress_F_arr,
    WP_soil=WP_soil_arr,
)

# THESIS FIGURE EXPORT - STANDALONE (NO OTHER PYTHON FILE NEEDED)
# Saves in Downloads/quinoa_thesis_figures and prints exact location.

OUTPUT_FOLDER = None

def simulate(rain, salt, f):
    return run_season(float(f), float(rain), 7.0, float(salt))

def export(fig, name, folder):
    for ext in ('png', 'pdf', 'svg'):
        destination = folder / f'{name}.{ext}'
        fig.savefig(destination, dpi=600 if ext == 'png' else None,
                    facecolor='white', bbox_inches='tight', pad_inches=0.12)
        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError(f'Export failed: {destination}')
        print('SAVED:', destination.resolve(), flush=True)
    plt.close(fig)

def main():
    if OUTPUT_FOLDER:
        folder = Path(OUTPUT_FOLDER).expanduser()
    else:
        downloads = Path.home() / 'Downloads'
        folder = (downloads if downloads.is_dir() else Path.cwd()) / 'quinoa_thesis_figures'

    folder.mkdir(parents=True, exist_ok=True)
    print('\nSAVING FIGURES TO:', folder.resolve(), flush=True)
    print('Current working directory:', Path.cwd(), flush=True)

    soil_volume = Soil_volume
    plt.rcParams.update({
        'font.family':'DejaVu Sans','font.size':10,
        'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':9,
        'pdf.fonttype':42,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False
    })

    # Accessible visual encoding: colour + marker + line style.
    # Salinity determines colour and marker; rainfall determines line style.
    salt_styles = {
        0:   dict(color='#0072B2', marker='o'),
        150: dict(color='#D55E00', marker='s'),
        300: dict(color='#009E73', marker='^'),
    }
    rain_styles = {250: (0, (3.5, 2.5)), 450: '-'}

    fgrid = np.round(np.arange(0.2, 1.401, 0.1), 1)
    fig, ax = plt.subplots(figsize=(7.1, 4.55), layout='constrained')
    for rain in (250, 450):
        for salt in (0, 150, 300):
            yy = [simulate(rain, salt, f).Wg[-1] for f in fgrid]
            st = salt_styles[salt]
            ax.plot(fgrid, yy, color=st['color'], ls=rain_styles[rain],
                    marker=st['marker'], markersize=4.0, markerfacecolor='white',
                    markeredgewidth=1.2, lw=1.9,
                    label=f'{rain} mm, {salt} mM')
    ax.set(xlim=(0.17, 1.43), xlabel='Water-use response factor (F)',
           ylabel='Simulated grain yield (g m$^{-2}$)')
    ax.set_xticks(np.arange(0.2, 1.41, 0.2))
    ax.grid(alpha=.17)
    ax.legend(ncol=2, loc='best', frameon=False, fontsize=10,
              title='Rainfall, initial NaCl', title_fontsize=10,
              handlelength=3.4, handletextpad=0.8, columnspacing=1.5,
              markerscale=0.85, numpoints=1)
    export(fig, 'Figure_1_grain_yield', folder)

    # Four F values use different colours and line styles, WITHOUT markers.
    fvalues = [0.2, 0.6, 1.0, 1.4]
    f_styles = {
        0.2: dict(color='#7B3294', linestyle='-'),
        0.6: dict(color='#0072B2', linestyle='--'),
        1.0: dict(color='#009E73', linestyle=':'),
        1.4: dict(color='#D55E00', linestyle='-.'),
    }
    fig, axs = plt.subplots(3, 2, figsize=(7.1, 7.6), sharex=True,
                            layout='constrained')
    for j, salt in enumerate([150, 300]):
        axs[0, j].set_title(f'Initial soil NaCl: {salt} mM', pad=9)
        for f in fvalues:
            out = simulate(250, salt, f)
            das = out.DOY - out.DOY[0]
            vals = [100 * out.Water_soil / soil_volume,
                    out.LAI,
                    np.diff(out.Cum_tr_crop, prepend=out.Cum_tr_crop[0])]
            for r, v in enumerate(vals):
                st = f_styles[f]
                axs[r, j].plot(das, v, color=st['color'],
                               linestyle=st['linestyle'], lw=1.6,
                               label=f'F = {f:.1f}')
        for r in range(3):
            a = axs[r, j]
            a.axvline(80, color='#777777', ls=(0, (5, 4)), lw=.85)
            a.grid(alpha=.15)
            a.set_xlim(0, 120)
        axs[2, j].set_xlabel('Days after sowing')
    for r, lab in enumerate(['Soil VWC (%)', 'Leaf area index (LAI)',
                             'Daily transpiration (mm d$^{-1}$)']):
        axs[r, 0].set_ylabel(lab)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc='outside lower center',
               frameon=False, fontsize=12, handlelength=3.0,
               handletextpad=0.8, columnspacing=1.6)
    export(fig, 'Figure_2_water_use_diagnostics_250mm', folder)
    print('\nFILES SAVED:')
    for p in sorted(folder.iterdir()):
        if p.name.startswith(('Figure_1_', 'Figure_2_')):
            print(p.resolve(), f'({p.stat().st_size:,} bytes)')

if __name__ == "__main__":
    main()
