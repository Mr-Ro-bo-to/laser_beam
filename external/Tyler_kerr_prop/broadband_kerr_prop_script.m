clear all;

% All dimensions in units of m
% Multistep 2 uses different dimensions for x and y, multistep 1 uses the
% same dimension (N) at the beginning.
% broadband efforts

% Temporal dispersion is very similar to that in Alex's dispersion code
% (10fs @800nm broadens to ~29fs in 1mm YAG)

% narrowband pulses at 515nm and 800nm seem to agree with what is predicted
% for ideal Gaussian (linear).

% Seems to model linear propagation of broadband pulses with diffraction

% Now generalized to include Kerr effect SINGLE FREQUENCY

% Seems to do self focusing, and agrees somewhat with Frantisek's 1D self
% focusing code using hankel decompostition

tic

% PHYSICAL QUANTITIES
c=3e8;
mu=12.566e-7;
eo=8.854e-12;
eta=sqrt(mu/eo);


% Beam Parameters
w0x=10e-3;         % Initial beam x radius
w0y=w0x;            % Initial beam y radius
%lambda_lim=[500e-9, 1000e-9];     % Wavelength limits
lambda_carrier=830e-9;            % wavelength for frame of pulse
Nt=2^8;         % number of frequency components
Z=.01;              % Distance to travel
Eo=30e-3;              % initial pulse energy
Rix=inf;            % Initial radius of curvature x
Riy=Rix;            % Initial radius of curvature y
Tfwhm=12e-15;       % Temporal duration
propangle=0;        % Angle of propagation (in x direction)
mshape=9;          % supergaussian mshape factor (as in Agrawal)
%i_modamp=.06;   % amplitude of intensity modulation (wrt supergauss amp)
Nz=1000;              % number of points in z
N=2^5;              % number of points in x and y
i_modamp=0;
material=11;     % choose material (FOR NOW ONLY USE ISOTROPIC)

i_per_x=1*w0x;   % spatial period of intensity modulation (x)
i_per_y=1*w0y;     %  spatial period of intensity modulation (y)
plat_curve=inf;       % "low freq" modulation on intensity plateau (inf = flat)
                      % multiplied by w0x and w0y in gaussian intensity
                      % "filter"
phaseweight=0;          % weight of phase "noise" on beam. 0 gives no phase noise
%phaseweight=0;
% N chosen as follows due to efficiency of FFT for powers of 2.

% define key parameters based on input
%omega_lim=2*pi*c./lambda_lim;
%omega=linspace(min(omega_lim),max(omega_lim),Nt);

To=Tfwhm/1.665;
Tmax=To*70;
omega_carrier=2*pi*c/lambda_carrier;

%% Turn on or off certain effects; numerical procedure stays the same

on_off_diff=1;      % diffraction (k is multiplier in KX,KY space if value = 0)
on_off_material=1;  % use given material or propagate in vacuum (material goes to 0 if value = 0)
on_off_kerr=1;      % Kerr nonlinearity (n2 goes to 0 if value = 0)

%% Create X,Y,T and Kx, Ky, OMEGA spaces

if on_off_material == 0
    material=10;
end

% Set up frequency and time space
dT=(2*Tmax)/Nt;         % tstep size
T=(-Nt/2:Nt/2-1)*dT;    % temporal grid
omega=(pi/Tmax)*[(0:Nt/2-1) (-Nt/2:-1)]; % omega should match fft
%omega=fftshift(omega);          % shift omega to match fft
1.0207
% Set up Z space
z=linspace(0,Z,Nz);
dz=z(2)-z(1);

% Set up x and y space and initial gaussian
x=linspace(-3*w0x,3*w0x,N);
y=linspace(-3*w0y,3*w0y,N);

dx=x(2)-x(1);
dy=y(2)-y(1);
dA=dx*dy;

xspan=max(x)-min(x);
yspan=max(y)-min(y);

[X,Y]=meshgrid(x,y);

% Set up k space based on position space parameters
kx1=mod(.5+(0:(N-1))/(N),1)-.5;
kx=kx1*(2*pi/dx);
ky1=mod(.5+(0:(N-1))/N,1)-.5;
ky=ky1*(2*pi/dy);
[KX,KY]=meshgrid(kx,ky);

%% Calculate k vectors for spectrum and group velocity at carrier wavelength
lambda=2*pi*c./(omega+omega_carrier);            % create lambda vector

[ind,k]=k_build_1wave(c,0,0,material,omega+omega_carrier,1); % wavevectors for all omega
[ind_0,k0]=k_build_1wave(c,0,0,material,2*pi*c./lambda_carrier,1)

vg=find_vg(c,lambda_carrier,0,0,material,0);  % find vg, for now empty of angular info
                                          % vg calculation agrees with
                                          % refractiveindex.info and SNLO
%% Get nonlinear properties of material
n2=nonlinear_prop(material);
Pcr=3.77*pi*ind_0./(2.*k0.^2.*n2);  % Critical power for self focusing
Pin=.94*Eo/Tfwhm;   % input peak power
zr=k0*w0x.^2/2;      % Rayleigh range (for x axis);
zc=.367*zr./sqrt((sqrt(Pin/Pcr)-.852)^2-.0219)
if on_off_kerr == 0
    n2=0;
end
%% Create Pulses

ftemp=exp(-.5*T.^2./To^2);        % create temporal profile
prof_init=exp(-((X.^2+Y.^2)./(w0x.^2)));   % initial profile
Edist_s=abs(prof_init).^2./sum(sum(abs(prof_init.^2))).*Eo;   % find spatial energy distribution
Edist_t=abs(ftemp).^2./sum(abs(ftemp).^2);   % normalize temporal profile

% create pulse storage array
for n=1:N
    for m=1:N
        f(n,m,:)=max(sqrt(2*eta./ind_0./dA.*Edist_s(n,m).*Edist_t./dT)).*ftemp;
    end
end
finitial=f;
init_intensity_GWcm2=max(max(max(eo*c*ind_0/2.*abs(finitial).^2)))/10^9/100^2

%% Pulse diagnostics, initial field storage

e_init=sum(sum(sum(abs(f).^2)));    % total pulse integral (for simulation error detection)

% CROSS SECTION IN MIDDLE
figure
subplot(2,1,1)
plot(T.*10^12,abs(squeeze(finitial(round(N/2),round(N/2),:))).^2./max(abs(squeeze(finitial(round(N/2),round(N/2),:))).^2))
xlabel('T (ps)')
ylabel('Power')

% SPECTRUM IN MIDDLE
subplot(2,1,2)
plot(fftshift(lambda).*10^9,fftshift(abs(squeeze(fft(f(round(N/2),round(N/2),:)))).^2)./ ...
    max(fftshift(abs(squeeze(fft(f(round(N/2),round(N/2),:)))).^2)))
xlabel('\lambda (nm)')
ylabel('Power')

% create empty vectors for other diagnostics
fplot=zeros(length(z),Nt);


%% Construct spectral phase mesh to account for diffraction at all frequencies
for n=1:Nt
    if on_off_diff == 1
        phasemesh(:,:,n)=sqrt(k(n).^2-KX.^2-KY.^2)-k0;
    elseif on_off_diff == 0
        phasemesh(:,:,n)=k(n)-k0;
    end
end

%figure
%surf(fftshift(phasemesh(:,:,Nt)))
% Absorptive boundaries
%Ab=absorb3D(x,y,50,.0001);  % Set up absorptive boundaries
% To eliminate absorptive boundaries set Ab to 1
Ab=1;

%% Define parameters for loop equations
kerr_coef=1i.*omega.*n2./c;

%% Propagation loop

figure         % create figure to show progress of loop graphically
%set(gca,'NextPlot','replacechildren');

% Make first half step with linear dispersion:

for m=1:N
    for n=1:N
        Ftemp(n,m,:)=fft(squeeze(f(n,m,:)));    % temporary F!!
    end
end
for p=1:Nt            
    F(:,:,p)=fft2(Ftemp(:,:,p));
    F(:,:,p)=F(:,:,p).*exp(1i.*0.5.*dz.*(phasemesh(:,:,p)-1/vg.*(omega(p)))); % phase shift in kx,ky,kz space
    Ftemp(:,:,p)=ifft2(F(:,:,p));
end
for m=1:N
    for n=1:N
        f(n,m,:)=ifft(squeeze(Ftemp(n,m,:)));   % back to x,y,T space
    end
end 
    e_conserved=sum(sum(sum(abs(f).^2)))./e_init

    % create peak intensity tracking array
    p_track_GWcm2=zeros(1,Nz);
    
% create Runge Kutta arrays
p1=F;
p2=F;
p3=F;
p4=F;

% BEGIN LOOP
%focusmesh=exp(-1i.*k0.*(X.^2+Y.^2)./(2*.1));

for q=1:Nz
    % Nonlinear Kerr effect, find kerr term as described in Couairon
    % Couairon and Galinis agree that Kerr term should break down to
    % 1i * omega_carrier * n0 * n2 * epsilon / 2 * |E|^2 E
    % Propagate over dz with 4th order Runge Kutta
    
    % Calculate nonlinear Kerr term in x,y,T space
 
    NL_K1=n2.*abs(f).^2.*f;
    NL_K2=n2.*abs(f+0.5*dz.*NL_K1).^2.*(f+0.5*dz.*NL_K1);
    NL_K3=n2.*abs(f+0.5*dz.*NL_K2).^2.*(f+0.5*dz.*NL_K2);
    NL_K4=n2.*abs(f+dz.*NL_K3).^2.*(f+dz.*NL_K3);
    
    %NL_K_coeff=1i.*ind_0.^2.*omega./(4*eta*c.*ind'); % coefficient for Kerr term
    NL_K_coeff=1i.*omega_carrier.*(ind').*eo./2.*(1+omega./omega_carrier);
    %max(max(max(NL_K1)))
    %max(max(max(NL_K2)))
    %max(max(max(NL_K3)))
    %max(max(max(NL_K4)))
    % Transform nonlinear Kerr term from x,y,T to kx,ky,w space
    
    for m=1:N
        for n=1:N
            p1(n,m,:)=fft(squeeze(NL_K1(n,m,:)));
            p2(n,m,:)=fft(squeeze(NL_K2(n,m,:)));
            p3(n,m,:)=fft(squeeze(NL_K3(n,m,:)));
            p4(n,m,:)=fft(squeeze(NL_K4(n,m,:)));
        end
    end

    for p=1:Nt
        p1(:,:,p)=NL_K_coeff(p).*fft2(p1(:,:,p));
        p2(:,:,p)=NL_K_coeff(p).*fft2(p2(:,:,p));
        p3(:,:,p)=NL_K_coeff(p).*fft2(p3(:,:,p));
        p4(:,:,p)=NL_K_coeff(p).*fft2(p4(:,:,p));
    end

    % try something:
    %p2=p1;
    %p3=p1;
    %p4=p1;
    % perform Runge Kutta step to propagate F by dz
    F=F+dz./6.*(p1+2.*p2+2.*p3+p4);

    rk_step_done=q;
    % Perform linear propagation by dz in kx,ky,w space, begin
    % transformation back to x,y,t space by performing x,y transform
    for p=1:Nt            
        F(:,:,p)=F(:,:,p).*exp(1i.*dz.*(phasemesh(:,:,p)-1/vg.*(omega(p))));
        % transform back to x,y space
        Ftemp(:,:,p)=ifft2(F(:,:,p));
    end
    % transform back to x,y,t with final t transform
    for m=1:N
        for n=1:N
            f(n,m,:)=ifft(squeeze(Ftemp(n,m,:)));
        end
    end

    disp_step_done=q;
    pcnt_done=q./Nz.*100
    e_conserved=sum(sum(sum(abs(f).^2)))./e_init
    fplot(q,:)=abs(squeeze(f(round(N/2),round(N/2),:))).^2;
    %Pplot(q,:)=squeeze(Pxyt(round(N/2),round(N/2),:));
    Fplot(q,:)=abs(fftshift(squeeze(Ftemp(round(N/2),round(N/2),:)))).^2;
    %surf(imag(p1(:,:,round(Nt/2))))
    %shading interp
    %plot(x,abs(f(:,round(N/2),round(Nt/2))).^2)
    %surf(X,Y,imag(f(:,:,round(Nt/2))))
    plot(T,fplot)
    MOV_FRAME(q)=getframe;
    p_track_GWcm2(q)=eo*c*ind_0/2.*max(max(max(abs(f).^2)))*10^-9/100^2;
    pp_track=p_track_GWcm2(q);
end


%% Output Diagnostics

[dummy,index]=max(max(max(abs(f).^2)));

figure
subplot(2,1,1)
plot(T.*10^12,abs(squeeze(finitial(round(N/2),round(N/2),:))).^2./max(abs(squeeze(finitial(round(N/2),round(N/2),:))).^2), ...
    T.*10^12,abs(squeeze(f(round(N/2),round(N/2),:))).^2./max(abs(squeeze(f(round(N/2),round(N/2),:))).^2))
xlabel('T (ps)')
ylabel('Power')
subplot(2,1,2)
plot(fftshift(lambda).*10^9,fftshift(abs(squeeze(fft(finitial(round(N/2),round(N/2),:)))).^2)./ ...
    max(fftshift(abs(squeeze(fft(finitial(round(N/2),round(N/2),:)))).^2)), ...
    fftshift(lambda).*10^9,fftshift(abs(squeeze(fft(f(round(N/2),round(N/2),:)))).^2)./ ...
    max(fftshift(abs(squeeze(fft(f(round(N/2),round(N/2),:)))).^2)))
xlabel('\lambda (nm)')
ylabel('Power')


figure
plot(z,p_track_GWcm2)
title('Peak intensity')
xlabel('z (m)')
ylabel('Peak intensity (GW/cm^2)')

figure
subplot(1,2,1)
surf(X.*10^3,Y.*10^3,abs(finitial(:,:,round(Nt/2))).^2./max(max(abs(finitial(:,:,round(Nt/2))).^2)))
title('Initial profile')
xlabel('X (mm)')
ylabel('Y (mm)')
shading interp
%lighting phong
view(0,90)
colorbar

subplot(1,2,2)
surf(X.*10^3,Y.*10^3,abs(f(:,:,index)).^2./max(max(abs(f(:,:,index)).^2)))
shading interp
%lighting phong
view(0,90)
colorbar
title({['Output profile at pulse peak after ',num2str(Z),' m']})
xlabel('X (mm)')
ylabel('Y (mm)')



figure
surf(z,T,fplot')
title('Temporal evolution')
shading interp
view(0,90)
colorbar
xlim([min(z),max(z)])
ylim([min(T),max(T)])

figure
surf(z,fftshift(lambda).*10^9,log10(Fplot'))
title('Spectral evolution (log_{10} scale)')
shading interp
view(0,90)
colorbar
xlim([min(z),max(z)])
ylim([min(lambda_carrier.*10^9-500),max(lambda_carrier.*10^9+3000)])

figure
surf(z,fftshift(lambda).*10^9,Fplot')
title('Spectral evolution (linear scale)')
shading interp
view(0,90)
colorbar
xlim([min(z),max(z)])
ylim([min(lambda_carrier.*10^9-500),max(lambda_carrier.*10^9+3000)])

%{
for n=1:line_dens-ceil((line_dens*xsamp-N)./xsamp)
    fdiagx(n,:)=squeeze(f(n*xsamp,floor(N/2),:));
end

figure
colormap(gray(1))
waterfall(T,xdiag,abs(fdiagx).^2)
xlabel('T')
ylabel('X')
zlabel('Power')
%}

figure
plot(T,abs(squeeze(f(round(N/2),round(N/2),:))).^2./max(abs(squeeze(f(round(N/2),round(N/2),:))).^2), ...
    T,abs(squeeze(finitial(round(N/2),round(N/2),:))).^2./max(abs(squeeze(finitial(round(N/2),round(N/2),:))).^2))
xlabel('T')
ylabel('Power')
legend('Final','Initial')
toc
%areafinitial=sum(sum(dx.*dy.*abs(finitial).^2));
%areaf=sum(sum(dx.*dy.*abs(f).^2));
%power_ratio=areaf/areafinitial

% Check of code by comparing analytic solution of collimated beam
% propagation to the output of the code.  It is in agreement!
% ---------------------------------------------------------------
%{
w0=w0x;
zr=pi*w0^2/lambda;
wz=w0*sqrt(1+(Z/zr)^2);
fan=amp*w0/wz.*exp(-x.^2./(wz^2));
%}
% ---------------------------------------------------------------

%{
figure
subplot(2,2,1);
surf(x,z,abs(Efieldx).^2)
view(0,90)
shading interp;
colormap hot;
title('X Cross Section')
xlabel('X')
ylabel('Z')
subplot(2,2,2);
surf(y,z,abs(Efieldy).^2)
view(0,90)
shading interp;
colormap hot;
title('Y Cross Section')
xlabel('Y')
ylabel('Z')

subplot(2,2,3);
plot(x,abs(Efieldxi).^2,x,abs(Efieldx(length(z),:)).^2)
title('Initial vs Final Intensities (X)')
subplot(2,2,4);
plot(y,abs(Efieldyi).^2,y,abs(Efieldy(length(z),:)).^2)
title('Initial vs Final Intensities (Y)')

figure
plot(x,abs(Efieldxi).^2)
title({['Initial field cross section'],['Energy outside 20mm: ',num2str(.1*round(10*(e_out))),'%']})
%}