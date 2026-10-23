function [n2,rho_nt,tau_rec, sigma, Ug, tau_col] = nonlinear_prop(material)

% Table of nonlinear properties for common materials

if material == 10
    n2=6.5e-20;             % m^2/W, Galinis, PRA 92 033857 2015
    rho_nt=2.1e22*100^3;    % m^-3, neautral molecule density
    tau_col=0.1e-15;        % s, collision time
    sigma=5.6e-22;          % m^2, inverse Bremsstrahlung cross section
    tau_rec=1e-12;          % s, recombination time
    Ug=6.5*1.69e-19;        % J, bandgap energy        
elseif material == 11       % fused silica
    n2=3e-20;
    rho_nt=0;
    tau_col=0;
    sigma=0;
    tau_tec=0;
    Ug=0;
elseif material == 0
    n2=0;     % m^2/W, same as YAG for testing dispersionless simulation
elseif material == 1        % air
    n2=3.6e-23;
    rho_nt=0;
    tau_col=0;
    sigma=0;
    tau_tec=0;
    Ug=0;
end
    

end

