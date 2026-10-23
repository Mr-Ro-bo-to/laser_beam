function [n,k] = k_build_1wave(c,theta,phi,material,omega, ...
    f_or_s)

% modified from OPCPA code
% THETA IS NOT A VECTOR, it takes full omega vector and finds index and k's

% f_or_s corresponds to fast or slow index of refraction:
% f_or_s = 0   FAST
% f_or_s = 1   SLOW

% theta and phi arguments should be given in DEGREES
deg_to_rad=pi/180;
theta=deg_to_rad*theta;
phi=deg_to_rad*phi;

lambda=2*pi*c./(omega);

% get index ellipsoid based on material and wavelengths
[nx,ny,nz]=n_ellipse(material,lambda);

% Construct transformation matrices to transform from PUMP BEAM FRAME to CRYSTAL
% FRAME

T=[cos(theta).*cos(phi) -sin(phi) sin(theta).*cos(phi); ...
    cos(theta).*sin(phi) cos(phi) sin(theta).*sin(phi); ...
    -sin(theta) 0 cos(theta)];

% Construct unit vector in direction of kz in crystal basis
% SIGNAL unit vector in PUMP basis

s=[sin(theta).*cos(phi); sin(theta).*sin(phi); cos(theta)];

% Find fast and slow indices of refraction for pump and signal waves
B=s(1).^2.*(1./ny.^2+1./nz.^2)+ ...
    s(2).^2.*(1./nx.^2+1./nz.^2)+ ...
    s(3).^2.*(1./ny.^2+1./nx.^2);
C=s(1).^2./(ny.^2.*nz.^2)+ ...
    s(2).^2./(nx.^2.*nz.^2)+ ...
    s(3).^2./(ny.^2.*nx.^2);

nf=sqrt(2./(B+sqrt(B.^2-4.*C)));
ns=sqrt(2./(B-sqrt(B.^2-4.*C)));

if f_or_s == 0
    n = real(nf);           % Pump is always fast for most phase matching
elseif f_or_s == 1
    n = real(ns);
end
size(n)
%n=[n; n_sig];
k=2*pi.*n'./lambda;

