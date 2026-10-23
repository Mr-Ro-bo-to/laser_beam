function vg=find_vg(c,lambda_center,theta,phi,material,f_or_s)

% Theta must be in degrees!!!

%  agrees with SNLO to 3rd or 4th decimal place (for BBO at 290K)
% SNLO gives c/vg !!!

% Also agrees with group index (c/ng = vg) given at refractiveindex.info

% Updated to take a single wavelength, not a vector used in OPCPA code.
% This makes it more general.

% FIND K VECTORS FOR temp FREQUENCY COMPONENTS

% f_or_s corresponds to fast or slow index of refraction:
% f_or_s = 0   FAST
% f_or_s = 1   SLOW

% theta and phi arguments should be given in DEGREES
deg_to_rad=pi/180;
theta=deg_to_rad*theta;
phi=deg_to_rad*phi;

% Define crystal refractive indices in CRYSTAL FRAME
% Use index stored in material to choose material to model

lambda=.95*lambda_center:.001*lambda_center:1.05*lambda_center;

[ nx, ny, nz ] = n_ellipse(material,lambda');

% Construct unit vector in direction of kz in crystal basis
s=[sin(theta).*cos(phi); sin(theta).*sin(phi); cos(theta)];

% Find fast and slow indices of refraction for pump wave
B=s(1).^2.*(1./ny(1,:).^2+1./nz(1,:).^2)+ ...
    s(2).^2.*(1./nx(1,:).^2+1./nz(1,:).^2)+ ...
    s(3).^2.*(1./ny(1,:).^2+1./nx(1,:).^2);
C=s(1).^2./(ny(1,:).^2.*nz(1,:).^2)+ ...
    s(2).^2./(nx(1,:).^2.*nz(1,:).^2)+ ...
    s(3).^2./(ny(1,:).^2.*nx(1,:).^2);

nf=sqrt(2./(B+sqrt(B.^2-4.*C)));
ns=sqrt(2./(B-sqrt(B.^2-4.*C)));

if f_or_s == 0
    n = real(nf);           % Pump is always fast for most phase matching
elseif f_or_s == 1
    n = real(ns);
end

n_center=n(round(length(n)/2))

% Calculate derivatives of n with respect to lambda

for q=1:length(n)
    if q < length(n)
        
        dndl1(q)=(n(q+1)-n(q))./((lambda(q+1)-lambda(q)));
    else
        dndl1(q)=dndl1(q-1);
    end
end

[dummy,ind]=min(abs(lambda_center-lambda));

vg=c/(n_center-lambda_center.*(dndl1(ind)));
