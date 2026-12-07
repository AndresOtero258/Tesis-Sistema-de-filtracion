%% TRABAJO DE GRADO: Sistema de filtración radial
%% Ingeniería Mecánica
%% Sebastian Lopez Puni, Andres Felipe Otero Gaitan

% Se limpia el espacio de trabajo

clc; close all; clear variables;

% SECCIÓN 1 — Datos de entrada
% (físicos, geométricos y operativos)

% 1.1 Temperatura del Fluido y constantes físicas 

T   = 293.15;            % [K]      temperatura
rho = 997;               % [kg/m^3] densidad del agua
mu  = 1e-3;              % [Pa·s]   viscosidad dinámica
nu  = mu / rho;          % [m^2/s]  viscosidad cinemática 
g   = 9.81;              % [m/s^2]  gravedad

% 1.2 Propiedades y caracteristicas del lecho (GAC) 

dc        = 0.2e-3;      % [m] diámetro efectivo 
epsL      = 0.58;        % [-] porosidad del lecho
rhop      = 1399;        % [kg/m^3] densidad de grano (GAC)
phi_shape = 0.75;        % [-] factor de forma 

% 1.3 Propiedades del floculo y constantes del modelo analítico

dp    = 1e-7;            % [m] diámetro de la particula del floc
Ha    = 1e-20;           % [J] constante de Hamaker
kB    = 1.381e-23;       % [J/K] constante de Boltzmann
alpha = 1;               % [-] eficiencia de adhesión 

% 1.4 Caudal de operación 

Q = 5.5556e-5;           % [m^3/s] 200 L/h 

% 1.5 Dimensiones de la mallas

% Malla externa 60x60
dmesh_ext = 0.223e-3;    % [m] abertura de malla
tp_ext    = 0.20e-3;     % [m] diámetro del hilo
tm_ext    = 0.20e-3;     % [m] espesor de malla
phi_mesh  = 0.75;        % [-] factor de forma malla

% Malla interna 120x120

dmesh_int = 0.132e-3;    % [m] abertura de malla
tp_int    = 0.08e-3;     % [m] diámetro del hilo
tm_int    = 0.08e-3;     % [m] espesor de la malla


% SECCIÓN 2  — Limites de las variables de decisión

% Velocidad de filtración
vf_min = 120/(3600*24);  % [m/s] 120 m/día
vf_max = 200/(3600*24);  % [m/s] 200 m/día

% Profundidad del lecho filtrante
L_min  = 0.01;           % [m]
L_max  = 0.06;           % [m]

% Altura del filtro
H_min  = 0.10;           % [m]
H_max  = 0.30;           % [m]

%Limites para el algoritmo NSGA-II
lb = [vf_min, L_min, H_min];
ub = [vf_max, L_max, H_max];
nvars = numel(lb);

% SECCIÓN 3 — Restricciones geometricas no lineales

%  Función de restricciones no lineales para algoritmo NSGA-II

k_Rext = 2;              % H >= 2*Rext
Rs_min = 20e-3;          % [m] Rs >= 20 mm
nonlcon = @(x) restricciones_geometricas(x, Q, tm_ext, tm_int, k_Rext, Rs_min);

% SECCIÓN 4 — Extremos de las funciones objetivo

% Funcion local para determinar los valores extremos de la funcion objetivo
% eficiencia de remocion

[EfMin, EfMax] = calcular_extremos_eficiencia(vf_min, vf_max, L_min, L_max, ...
    epsL, mu, dp, dc, Ha, kB, T, g, rhop, rho, alpha);

% Funcion local para determinar los valores extremos de la funcion objetivo
% eficiencia de Potencia hidraulica

[Potmin, Potmax] = calcular_extremos_potencia(Q, vf_min, vf_max, ...
    L_min, L_max, H_min, H_max, ...
    epsL, nu, phi_shape, dc, g, rho, ...
    tm_ext, tm_int, tp_ext, tp_int, ...
    phi_mesh, dmesh_ext, dmesh_int);

% SECCIÓN 5 — Función para el algoritmo Multiobjetivo
% funcion que alberga las dos funciones objetivo normalizadas 

funcion = @(x)[ ...
    EFICIENCIA(x, epsL, mu, dp, dc, Ha, kB, T, g, rhop, rho, alpha, EfMin, EfMax), ...
    POTENCIA(Q, x, epsL, nu, phi_shape, dc, g, rho, Potmin, Potmax, ...
             tm_ext, tm_int, tp_ext, tp_int, phi_mesh, dmesh_ext, dmesh_int) ...
    ];

% SECCIÓN 6  — Algoritmo de optimización NSGA-II

% Se alista los vectores para el criterio LINMAP y los frentes de Pareto
num_ejecuciones = 20;

soluciones_linmap = nan(num_ejecuciones, nvars);
objetivos_linmap  = nan(num_ejecuciones, 2);
distancias_linmap = nan(num_ejecuciones, 1);
indices_linmap    = nan(num_ejecuciones, 1);

frentes_x    = cell(num_ejecuciones,1);
frentes_fval = cell(num_ejecuciones,1);

% Ciclo for (bucle) itera el algoritmo de i=1 a n=20

options = optimoptions('gamultiobj', ...
    'PopulationSize', 50, ...          % tamaño de población
    'MaxGenerations', 200*nvars, ...   % máximo de generaciones
    'Display', 'iter');               

for i = 1:num_ejecuciones
    % semilla aleatoria - metaheuristica estocastica 
    rng(5 + 100*i)
    fprintf('Ejecución %d de %d\n', i, num_ejecuciones);
    
    % gamultiobjt - funcion de MATLAB que ejecuta
    % el algoritmo NSGA-II
    [x_opt, fval_opt] = gamultiobj(funcion, nvars, ...
        [], [], [], [], lb, ub, nonlcon, options);
  
    % x_opt - valores de las variables de decisión
    % fval_opt - valores de las funciones objetivos para dichas variables

    frentes_x{i}    = x_opt;
    frentes_fval{i} = fval_opt;
    
    % Criterio LINMAP 
    % distancia euclidiana al origen del espacio normalizado
    distancias = sqrt(fval_opt(:,1).^2 + fval_opt(:,2).^2);
    [min_dist, idx_min] = min(distancias);
    
    soluciones_linmap(i, :) = x_opt(idx_min, :);
    objetivos_linmap(i, :)  = fval_opt(idx_min, :);
    distancias_linmap(i)    = min_dist;
    indices_linmap(i)       = idx_min;
end


%SECCIÓN 7 — Union de los frentes de Pareto

todos_x    = vertcat(frentes_x{:});
todos_fval = vertcat(frentes_fval{:});

todos_x_plot    = todos_x;
todos_fval_plot = todos_fval;

todos_fval_r = round(todos_fval_plot, 8);
[~, idx_unique]  = unique(todos_fval_r, 'rows', 'stable');

todos_fval_plot = todos_fval_plot(idx_unique, :);
todos_x_plot    = todos_x_plot(idx_unique, :);

% SECCIÓN 8 - Selección de solución competitiva por criterio de LINMAP

[mejor_distancia, idx_mejor] = min(distancias_linmap);
mejor_solucion  = soluciones_linmap(idx_mejor, :);
mejor_objetivos = objetivos_linmap(idx_mejor, :);

disp('Configuración de optimoptions:');
disp(options);


% Gráfica de solución competitiva por LINMAP

fprintf('\n=== MEJOR SOLUCIÓN LINMAP ===\n');
fprintf('vf = %.6e m/s\n', mejor_solucion(1));
fprintf('L  = %.6f m\n',   mejor_solucion(2));
fprintf('H  = %.6f m\n',   mejor_solucion(3));
fprintf('Eficiencia normalizada = %.6f\n', mejor_objetivos(1));
fprintf('Potencia normalizada    = %.6f\n', mejor_objetivos(2));
fprintf('Distancia LINMAP        = %.6f\n', mejor_distancia);

% Se elimina el adimensionamiento de las funciones objetivo

eta_real = EfMax - mejor_objetivos(1) * (EfMax - EfMin);
P_real   = Potmin + mejor_objetivos(2) * (Potmax - Potmin);

fprintf('Eficiencia real η = %.8f\n',   eta_real);
fprintf('Potencia real P   = %.8f W\n', P_real);

% SECCIÓN 9 - Tabla que recopila los datos de cada ejecución 
% del algoritmo NSGA -II

N = size(todos_x, 1);
Rs_vec   = zeros(N,1);
d_vec    = zeros(N,1);
Rext_vec = zeros(N,1);
vf_vec2  = zeros(N,1);
L_vec2   = zeros(N,1);
H_vec2   = zeros(N,1);

for i = 1:N
    [Rs_vec(i), d_vec(i), Rext_vec(i), vf_vec2(i), L_vec2(i), H_vec2(i)] = ...
        geom_radial(todos_x(i,:), Q, tm_ext, tm_int);
end

Resultado_geo = [todos_x, Rs_vec, d_vec, Rext_vec, todos_fval];
Resultado_tbl = array2table(Resultado_geo, ...
    'VariableNames', {'vf','L','H','Rs','d','Rext','F1_inef','F2_pot'});
disp(Resultado_tbl)

%SECCIÓN 10 -  Geometria derivada de la solución competitiva

[Rs_opt, d_opt, Rext_opt, ~, ~, ~] = geom_radial(mejor_solucion, Q, tm_ext, tm_int);

eta_linmap_real = EfMax - objetivos_linmap(:,1) .* (EfMax - EfMin);
P_linmap_real   = Potmin + objetivos_linmap(:,2) .* (Potmax - Potmin);

tabla_linmap = array2table([soluciones_linmap, objetivos_linmap, ...
                            eta_linmap_real, P_linmap_real, distancias_linmap], ...
    'VariableNames', {'vf','L','H','F1_inef','F2_pot','eta_real','P_real','LINMAP'});
disp(tabla_linmap)

tabla_optimo = array2table([ ...
    mejor_solucion, Rs_opt, d_opt, Rext_opt, mejor_objetivos, eta_real, P_real, mejor_distancia ...
    ], ...
    'VariableNames', {'vf','L','H','Rs','d','Rext','F1_ef','F2_pot','eta_real','P_real','LINMAP'}, ...
    'RowNames', {'Mejor_LINMAP'});
disp(tabla_optimo)

% SECCIÓN 11 - Gráficas 


% --- Figura 3: espacio normalizado de Pareto
figure(3)
plot(todos_fval_plot(:,2), todos_fval_plot(:,1), 'o', 'Color', [0.6 0.6 0.6], ...
    'MarkerSize', 4, 'DisplayName', 'Pareto acumulado')
hold on
plot(objetivos_linmap(:,2), objetivos_linmap(:,1), 's', ...
    'Color', [0 0.6 0], 'MarkerSize', 7, 'LineWidth', 1.2, ...
    'DisplayName', 'LINMAP por ejecución')
plot(mejor_objetivos(2), mejor_objetivos(1), 'rp', ...
    'MarkerSize', 12, 'MarkerFaceColor', 'r', ...
    'DisplayName', 'Solución competitiva')
grid on
legend('Location','best')
xlabel('Potencia normalizada')
ylabel('Eficiencia normalizada')
title('Frente de Pareto – espacio normalizado')

% --- Figura 4: valores reales del Frente de Pareto

VReficiencia_plot = EfMax  - todos_fval_plot(:,1) .* (EfMax  - EfMin);
VRpotencia_plot   = Potmin + todos_fval_plot(:,2) .* (Potmax - Potmin);

figure(4)
plot(VRpotencia_plot, VReficiencia_plot, 'o', 'Color', [0.6 0.6 0.6], ...
    'MarkerSize', 4, 'DisplayName', 'Pareto acumulado')
hold on
plot(P_linmap_real, eta_linmap_real, 's', ...
    'Color', [0 0.6 0], 'MarkerSize', 7, 'LineWidth', 1.2, ...
    'DisplayName', 'LINMAP por ejecución')
plot(P_real, eta_real, 'rp', ...
    'MarkerSize', 12, 'MarkerFaceColor', 'r', ...
    'DisplayName', 'Solución competitiva')
grid on
legend('Location','best')
xlabel('Potencia hidráulica [W]')
ylabel('Eficiencia \eta [-]')
title('Frente de Pareto – valores reales')


%% FUNCIONES LOCALES DEL ALGORITMO 

 % Funcion objetivo para la remoción de contaminantes

function eficiencia = efic(x, epsL, mu, dp, dc, Ha, kB, T, g, rhop, rho, alpha)
    vf = x(1);
    L  = x(2);

    gamma = (1 - epsL)^(1/3);
    As    = (2*(1 - gamma^5)) / (2 - 3*gamma + 3*gamma^5 - 2*gamma^6);
    NR    = dp / dc;
    Nv    = Ha / (kB*T);

    Pe = (3*pi*mu*dp*dc * vf) / (kB*T);
    Ng = (g*(rhop - rho)*dp^2) / (18*mu * vf);
    NA = Ha / (3*pi*mu*dp^2 * vf);

    etaD = 2.4  * As^(1/3) * NR^(-0.081) * Nv^(0.052) * Pe^(-0.715);
    etaG = 0.22 * NR^(-0.24) * Nv^(0.053) * Ng^(1.111);
    etaI = 0.55 * As * NA^(1/8) * NR^(1.675);

    etaT = etaD + etaG + etaI;
    const = 3*(1 - epsL)*alpha / (2*dc);

    eficiencia = 1 - exp(-const * etaT * L);
end

% Funcion objetivo para la potencia hidraulica 

function potencia = pot(x, Q, epsL, nu, phi_shape, dc, g, rho, ...
                        tm_ext, tm_int, tp_ext, tp_int, ...
                        phi_mesh, dmesh_ext, dmesh_int)
    vf = x(1);
    L  = x(2);
    H  = x(3);

    ReL = (phi_shape * dc * vf) / nu;
    fL  = 150*((1-epsL)/ReL) + 1.75;
    hL  = (fL/phi_shape) * ((1-epsL)/epsL^3) * (L/dc) * (vf^2/g);

    phi_fn = @(dmesh, tp) (pi*dmesh^2) / (4*((dmesh*sqrt(pi)*0.5) + tp)^2);

    por_mext = phi_fn(dmesh_ext, tp_ext);
    Re_ext   = (dmesh_ext * vf) / nu;
    f_ext    = 150*((1-por_mext)/Re_ext) + 1.75;
    h_ext    = (f_ext/phi_mesh) * ((1-por_mext)/por_mext^3) * (tm_ext/tp_ext) * (vf^2/g);
    por_int = phi_fn(dmesh_int, tp_int);
    Re_int  = (dmesh_int * vf) / nu;
    f_int   = 150*((1-por_int)/Re_int) + 1.75;
    h_int   = (f_int/phi_mesh) * ((1-por_int)/por_int^3) * (tm_int/tp_int) * (vf^2/g);
    A    = Q / vf;
    Rs   = A / (2*pi*H);
    d    = A^2 / (8*H^2*pi^2*(Rs + tm_int + tm_ext));
    Rext = Rs + tm_ext + tm_int + d + L;
    h_total = hL + h_ext + h_int;
    k_h = L + d + tm_int + tm_ext + Rs;
    potencia = rho * g * Q * (h_total + k_h);

end

% Funcion para calcular los extremos de las funcion objetivo
% de eficiencia

function [EfMin, EfMax] = calcular_extremos_eficiencia(vf_min, vf_max, ...
        L_min, L_max, epsL, mu, dp, dc, Ha, kB, T, g, rhop, rho, alpha)

    n_vf = 60;
    n_L  = 60;
    [VF, LL] = ndgrid(linspace(vf_min,vf_max,n_vf), linspace(L_min,L_max,n_L));

    ef_vec = zeros(numel(VF),1);
    for k = 1:numel(VF)
        ef_vec(k) = efic([VF(k), LL(k), 0], ...
            epsL, mu, dp, dc, Ha, kB, T, g, rhop, rho, alpha);
    end

    EfMin = min(ef_vec);
    EfMax = max(ef_vec);

    fprintf('\nExtremos de eficiencia\n');
    fprintf('  EfMin = %.10f\n', EfMin);
    fprintf('  EfMax = %.10f\n', EfMax);
end

% Funcion para calcular los extremos de las funcion objetivo
% de Potencia

function [Potmin, Potmax] = calcular_extremos_potencia(Q, vf_min, vf_max, ...
    L_min, L_max, H_min, H_max, epsL, nu, phi_shape, dc, g, rho, ...
    tm_ext, tm_int, tp_ext, tp_int, phi_mesh, dmesh_ext, dmesh_int)

    n_vf = 40;
    n_L  = 40;
    n_H  = 40;

    [VF, LL, HH] = ndgrid(linspace(vf_min,vf_max,n_vf), ...
                          linspace(L_min,L_max,n_L), ...
                          linspace(H_min,H_max,n_H));

    pot_vec = zeros(numel(VF),1);
    for k = 1:numel(VF)
        pot_vec(k) = pot([VF(k), LL(k), HH(k)], Q, epsL, nu, phi_shape, dc, g, rho, ...
            tm_ext, tm_int, tp_ext, tp_int, phi_mesh, dmesh_ext, dmesh_int);
    end

    Potmin = min(pot_vec);
    Potmax = max(pot_vec);

    fprintf('\nExtremos de potencia\n');
    fprintf('  Potmin = %.10f W\n', Potmin);
    fprintf('  Potmax = %.10f W\n', Potmax);
end

%funcion para normalizar (adimensional) la funcion objetivo de eficiencia

function FOefi = EFICIENCIA(x, epsL, mu, dp, dc, Ha, kB, T, g, rhop, rho, alpha, EfMin, EfMax)
    eta = efic(x, epsL, mu, dp, dc, Ha, kB, T, g, rhop, rho, alpha);
    den = max(EfMax - EfMin, eps);
    FOefi = (EfMax - eta) / den;
end

%funcion para normalizar (adimensional) la funcion objetivo de Potencia

function FOpot = POTENCIA(Q, x, epsL, nu, phi_shape, dc, g, rho, Potmin, Potmax, ...
                          tm_ext, tm_int, tp_ext, tp_int, phi_mesh, dmesh_ext, dmesh_int)
    P = pot(x, Q, epsL, nu, phi_shape, dc, g, rho, ...
            tm_ext, tm_int, tp_ext, tp_int, phi_mesh, dmesh_ext, dmesh_int);
    den = max(Potmax - Potmin, eps);
    FOpot = (P - Potmin) / den;
end

% funcion para calcular geometria derivada de una solucion del algoritmo
function [Rs, d, Rext, vf, L, H] = geom_radial(x, Q, tm_ext, tm_int)
    vf = x(1);
    L  = x(2);
    H  = x(3);

    A    = Q / vf;
    Rs   = A / (2*pi*H);
    d    = A^2 / (8*H^2*pi^2*(Rs + tm_int + tm_ext));
    Rext = Rs + tm_ext + tm_int + d + L;
end

 % funcion de las restricciones geometricas
function [c, ceq] = restricciones_geometricas(x, Q, tm_ext, tm_int, k_Rext, Rs_min)

    [Rs, ~, Rext, ~, ~, H] = geom_radial(x, Q, tm_ext, tm_int);

    % restricción de diseño la altura del filtro (H) es K veces el diametro
    c1 = k_Rext*Rext - H;   % H >= k_Rext*Rext

    % restricción de manufactura, un radio minimo de salida para evitar
    % soluciones no factibles 
    c2 = Rs_min - Rs;       % Rs >= Rs_min

    c   = [c1; c2];
    ceq = [];
end
