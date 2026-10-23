function [ nx, ny, nz ] = n_ellipse(material,lambda)
% Gives principle indices of refraction for range of materials lambda
% should be in meters on input

lambda_micron=10^6.*lambda';
if material == 0
%  ------------------- vacuum --------------------
    nx=1+0.*lambda_micron;
    ny=1+0.*lambda_micron;
    nz=1+0.*lambda_micron;
%  ------------------- vacuum --------------------
elseif material == 1
%  ------------------- air --------------------
nx=1+.05792105./(238.0185-lambda_micron.^2)+.00167917./(57.362-lambda_micron.^2);
ny=1+.05792105./(238.0185-lambda_micron.^2)+.00167917./(57.362-lambda_micron.^2);
nz=1+.05792105./(238.0185-lambda_micron.^2)+.00167917./(57.362-lambda_micron.^2);
%  ------------------- air --------------------
elseif material == 2
%  ------------------- KNBO3 Sellmeier equations --------------------
nx=sqrt(4.4208+.10044./(lambda_micron.^2-.054084)-.019592.*lambda_micron.^2);
ny=sqrt(4.8355+.12839./(lambda_micron.^2-.056342)-.025379.*lambda_micron.^2);
nz=sqrt(4.9873+.15149./(lambda_micron.^2-.064143)-.028775.*lambda_micron.^2);
%  ------------------- KNBO3 Sellmeier equations --------------------
elseif material == 3
%  ------------------- BBO Sellmeier equations --------------------
nx=sqrt(2.7359+.01878./(lambda_micron.^2-.01822)-.01354.*lambda_micron.^2);
ny=sqrt(2.7359+.01878./(lambda_micron.^2-.01822)-.01354.*lambda_micron.^2);
nz=sqrt(2.3753+.01224./(lambda_micron.^2-.01667)-.01516.*lambda_micron.^2);
%  ------------------- BBO Sellmeier equations --------------------
elseif material == 4
%  ------------------- LBO Sellmeier equations --------------------
nx=sqrt(2.4542+.0113./(lambda_micron.^2-.0114)-.0139.*lambda_micron.^2);
ny=sqrt(2.539+.0128./(lambda_micron.^2-.0119)-.0185.*lambda_micron.^2);
nz=sqrt(2.5865+.0131./(lambda_micron.^2-.0122)-.0186.*lambda_micron.^2);
%  ------------------- LBO Sellmeier equations --------------------
elseif material == 5
%  ------------------- LBO XY Sellmeier equations --------------------
% ONLY VALID IN XY PLANE
% THETA IS ANGLE WRT TO ACTUAL X AXIS AND PHI MUST ALWAYS BE ZERO
%nz=sqrt(2.4542+.0113./(lambda_micron.^2-.0114)-.0139.*lambda_micron.^2);
%nx=sqrt(2.539+.0128./(lambda_micron.^2-.0119)-.0185.*lambda_micron.^2);
%ny=sqrt(2.5865+.0131./(lambda_micron.^2-.0122)-.0186.*lambda_micron.^2);

% United crystals equations
%nz=sqrt(2.454140+0.011249./(lambda_micron.^2-0.011350)-0.014591.*lambda_micron.^2);
%nx=sqrt(2.539070+0.012711./(lambda_micron.^2-0.012523)-0.018540.*lambda_micron.^2);
%ny=sqrt(2.586179+0.013099./(lambda_micron.^2-0.011893)-0.017968.*lambda_micron.^2);


%nz=sqrt(2.454140+0.011249./(lambda_micron.^2-0.011350)-0.014591.*lambda_micron.^2);
%nx=sqrt(2.539070+0.012711./(lambda_micron.^2-0.012523)-0.018540.*lambda_micron.^2);
%ny=sqrt(2.586179+0.013099./(lambda_micron.^2-0.011893)-0.017968.*lambda_micron.^2);
% Roman's equations XY PLANE
% test Roman's sellmeier equations
nz=sqrt(2.4542+0.01125./(lambda_micron.^2-0.011350)-0.01388.*lambda_micron.^2);
nx=sqrt(2.5390+0.01277./(lambda_micron.^2-0.01189)-0.01848.*lambda_micron.^2);
ny=sqrt(2.5865+0.01310./(lambda_micron.^2-0.01223)-0.01861.*lambda_micron.^2);

%nz=sqrt(


%  ------------------- LBO XY Sellmeier equations --------------------
elseif material == 6
%  ------------------- BiBO Sellmeier equations --------------------
nx=sqrt(3.07317+.03292./(lambda_micron.^2-.03011)-.01257.*lambda_micron.^2);
ny=sqrt(3.16383+.04007./(lambda_micron.^2-.02545)-.01535.*lambda_micron.^2);
nz=sqrt(3.64825+.05458./(lambda_micron.^2-.02952)-.02019.*lambda_micron.^2);
%  ------------------- BiBO Sellmeier equations --------------------

elseif material == 7
    % NOT SURE ABOUT LiNbO3 #7 Sellmeier eqs...
%  ------------------- MgO:LiNbO3 Sellmeier equations --------------------
nx=sqrt(5.653+.1185./(lambda_micron.^2-.2091)+ ...
    89.61./(lambda_micron.^2-10.85^2)-1.97e-2.*lambda_micron.^2);
ny=sqrt(5.653+.1185./(lambda_micron.^2-.2091)+ ...
    89.61./(lambda_micron.^2-10.85^2)-1.97e-2.*lambda_micron.^2);
nz=sqrt(5.756+.0983./(lambda_micron.^2-.2020)+ ...
    189.32./(lambda_micron.^2-12.52^2)-1.32e-2.*lambda_micron.^2);
%  ------------------- MgO:LiNbO3 Sellmeier equations --------------------
elseif material == 8
%  ------------------- LiNbO3 Sellmeier equations --------------------
nx=sqrt(4.9048+.11768./(lambda_micron.^2-.04750)- ...
    2.7169e-2.*lambda_micron.^2);
ny=sqrt(4.9048+.11768./(lambda_micron.^2-.04750)- ...
    2.7169e-2.*lambda_micron.^2);
nz=sqrt(4.582+.099169./(lambda_micron.^2-.04443)- ...
    2.1950e-2.*lambda_micron.^2);
%  ------------------- LiNbO3 Sellmeier equations --------------------
elseif material == 9
%  ------------------- DKDP Sellmeier equations --------------------
nx=sqrt(2.240921+.009676393./(lambda_micron.^2-.015620153)+ ...
    2.2469564.*lambda_micron.^2./(lambda_micron.^2-126.920659));
ny=sqrt(2.240921+.009676393./(lambda_micron.^2-.015620153)+ ...
    2.2469564.*lambda_micron.^2./(lambda_micron.^2-126.920659));
nz=sqrt(2.126019+.008578409./(lambda_micron.^2-.011991324)+ ...
    .7844043.*lambda_micron.^2./(lambda_micron.^2-123.403407));
%  ------------------- DKDP Sellmeier equations --------------------
elseif material == 10
%  ------------------- YAG Sellmeier equations --------------------
nx=sqrt(1+2.282.*lambda_micron.^2./(lambda_micron.^2-.01185)+ ...
    3.27644.*lambda_micron.^2./(lambda_micron.^2-282.734));
ny=sqrt(1+2.282.*lambda_micron.^2./(lambda_micron.^2-.01185)+ ...
    3.27644.*lambda_micron.^2./(lambda_micron.^2-282.734));
nz=sqrt(1+2.282.*lambda_micron.^2./(lambda_micron.^2-.01185)+ ...
    3.27644.*lambda_micron.^2./(lambda_micron.^2-282.734));
%  ------------------- YAG Sellmeier equations --------------------
elseif material == 11
%  -------------------- Fused silica -------------------------------
nx=sqrt(1+0.6961663.*lambda_micron.^2./(lambda_micron.^2-.0684043.^2)+ ...
    0.4079426.*lambda_micron.^2./(lambda_micron.^2-.1162414.^2)+ ...
    0.8974794.*lambda_micron.^2./(lambda_micron.^2-9.896161.^2));
ny=sqrt(1+0.6961663.*lambda_micron.^2./(lambda_micron.^2-.0684043.^2)+ ...
    0.4079426.*lambda_micron.^2./(lambda_micron.^2-.1162414.^2)+ ...
    0.8974794.*lambda_micron.^2./(lambda_micron.^2-9.896161.^2));
nz=sqrt(1+0.6961663.*lambda_micron.^2./(lambda_micron.^2-.0684043.^2)+ ...
    0.4079426.*lambda_micron.^2./(lambda_micron.^2-.1162414.^2)+ ...
    0.8974794.*lambda_micron.^2./(lambda_micron.^2-9.896161.^2));
%  -------------------- Fused silica -------------------------------

end


end

