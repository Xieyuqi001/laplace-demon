# 深度阅读补充：chip_cooling

--- Page 1 ---
This model is licensed under the COMSOL Software License Agreement 6.3.
All trademarks are the property of their respective owners. See www.comsol.com/trademarks.
Electronic Chip Cooling

--- Page 2 ---
2 |  E L E C T R O N I C  C H I P  C O O L I N G
Introduction
This model is an introduction to simulations of device cooling. A device (here a chip 
associated to a heat sink) is cooled by a surrounding fluid, air in this case. This tutorial 
demonstrates the following important steps:
• Defining a heat rate on a domain using automatic volume computation.
• Modeling the temperature difference between two surfaces when a thermally thick layer 
is present.
• Including the radiative heat transfer between surfaces in a model.
In addition, this tutorial compares two approaches for modeling the air cooling. First, only 
the solid is represented and a convective cooling heat flux boundary condition is used to 
account for the heat transfer between the solid and the fluid. In a second step, the air 
domain is included in the model and a nonisothermal flow model is defined.
Model Definition
The modeled system describes an aluminum heat sink used for the cooling of an electronic 
chip, as shown in Figure 1.
Figure 1: Geometry of the heat sink and the electronic chip.
The heat sink represented in gray in Figure 1 is mounted inside a channel with a 
rectangular cross section. Such a setup is used to measure the cooling capacity of heat 
sinks. Air enters the channel at the inlet and exits the channel at the outlet. Thermal grease 
is used to improve the thermal contact between the base of the heat sink and the top 
surface of the electronic component. All other external faces are thermally insulated. The 
heat dissipated by the electronic component is equal to 5 W and is distributed through the 
chip volume.

--- Page 3 ---
3 |  E L E C T R O N I C  C H I P  C O O L I N G
The cooling capacity of the heat sink can be determined by monitoring the temperature 
in the electronic component.
The model solves a thermal balance for the electronic component, heat sink, and air 
flowing in the rectangular channel. Thermal energy is transferred by conduction in the 
electronic component and the aluminum heat sink. Thermal energy is transported by 
conduction and advection in the cooling air. Unless an efficient thermal grease is used to 
improve the thermal contact between the electronic component and the heat sink, the 
temperature field varies sharply there. The temperature is set at the inlet of the channel. 
The transport of thermal energy at the outlet is dominated by convection.
Initially, heat transfer by radiation between surfaces is neglected. This assumption is valid 
as the surfaces have low emissivity (close to 0), which is usually the case for polished metals. 
In a case where the surface emissivity is large (close to 1), the surface-to-surface radiation 
should be considered. This is done later in this tutorial, where the model is modified to 
account for surface-to-surface radiation at the channel walls and heat sink boundaries. 
Assuming that the surfaces have been treated with black paint, the surface emissivity is 
close to 1 in this second case.
The flow field is obtained by solving one momentum balance relation for each space 
coordinate (x, y, and z) and a mass balance equation. The inlet velocity is defined by a 
parabolic velocity profile for fully developed laminar flow. At the outlet, the normal stress 
is equal to the outlet pressure and the tangential stress is canceled. At all solid surfaces, the 
velocity is set to zero in all three spatial directions.
The thermal conductivity of air, heat capacity of air, and air density are all temperaturedependent material properties. You can find all of the settings in the physics interface for 
Conjugate Heat Transfer in COMSOL Multiphysics. The material properties, including 
their temperature dependence, are available in the Material Browser.
Results and Discussion
M O D E L I N G  U S I N G  C O N V E C T I V E  C O O L I N G  B O U N D A R Y  C O N D I T I O N
In this part of the model, only the solid domains are represented. Instead of computing 
the flow velocity, pressure, and temperature in the air channel, a convective cooling 
boundary condition is used at the heat sink boundaries. The approach enables very quick 
computations, but its accuracy relies on the heat transfer coefficient that is used to define 
the convective cooling condition. In this configuration, an empirical value, 10 W/(m2·K), 
is used.

--- Page 4 ---
4 |  E L E C T R O N I C  C H I P  C O O L I N G
Next, to model the thermal contact between the heat sink and the chip three hypotheses 
are considered. In a first simulation an ideal contact is assumed.
Figure 2: Temperature plot of the heat sink for the first configuration.
Under ideal conditions, the maximum temperature in the chip is about 85°C.

--- Page 5 ---
5 |  E L E C T R O N I C  C H I P  C O O L I N G
In the second simulation, a 50-µm-thick layer of air between the heat sink and the chip is 
assumed to create a thermal resistance.
Figure 3: Temperature plot of the heat sink for the second configuration.
The thermal resistance decreases the performance of the heat sink and the maximum 
temperature is close to 95°C.

--- Page 6 ---
6 |  E L E C T R O N I C  C H I P  C O O L I N G
Finally, a third configuration is tested where the thin layer contains thermal grease instead 
of air.
Figure 4: Temperature plot.
The maximum temperature is close to the one observed in the first configuration with an 
ideal thermal contact. This means that the effect of the thermal resistance is greatly 
reduced by the thermal grease, which has a higher thermal conductivity than air.
M O D E L I N G  U S I N G  N O N I S O T H E R M A L  F L O W  I N  T H E  C H A N N E L
Since the heat transfer coefficient is in general unknown, an alternative approach is 
suitable. In this part, a domain corresponding to the air channel is added to the geometry 
in order to compute the flow and the temperature field in the air. This leads to more 
computationally expensive simulations, but the approach is more general.

--- Page 7 ---
7 |  E L E C T R O N I C  C H I P  C O O L I N G
In Figure 5, the hot wake behind the heat sink is a sign of the convective cooling effects. 
The maximum temperature, reached in the electronic component, is about 85°C.
Figure 5: The surface plot shows the temperature field on the channel walls and the heat sink 
surface.
Compared with the first approach (without the air domain), the results are different. This 
shows that using a heat transfer coefficient that is not well known, as in the first approach, 
leads to inaccurate results.
In the second step, the temperature and velocity fields are obtained when surface-tosurface radiation is included and the surface emissivities are large. Figure 6 shows that the 
maximum temperature, about 75°C, is decreased by about 10°C when compared to the 

--- Page 8 ---
8 |  E L E C T R O N I C  C H I P  C O O L I N G
first case in Figure 5. This confirms that radiative heat transfer is not negligible when the 
surface emissivity is close to 1.
Figure 6: The effects of surface-to-surface radiation on temperature. The surface plot shows the 
temperature field on the channel walls and the heat sink surface.
Application Library path: Heat_Transfer_Module/Tutorials,
_Forced_and_Natural_Convection/chip_cooling
From the File menu, choose New.