function [best_sol, best_fit, history] = FOA(Omega, y, N, T, beta, epsilon, Stag_max, gamma)

% Flea Optimization Algorithm (FOA)
% Multi-criteria termination implemented

% Inputs:
% Omega      -> Data matrix (M x D)
% y          -> Labels
% N          -> Population size
% T          -> Max iterations
% beta       -> Binarization threshold
% epsilon    -> Convergence tolerance
% Stag_max   -> Stagnation limit
% gamma      -> Fitness weight

[M, D] = size(Omega);

%% Initialization
P = rand(N, D);                 % Flea positions in [0,1]
best_fit = -inf;
best_sol = zeros(1, D);
stagnation_cnt = 0;

history = zeros(T,1);

t = 1;

%% Main Optimization Loop
while true
    
    fitness = zeros(N,1);
    
    %% Evaluate each flea
    for i = 1:N
        
        % Binarization (feature selection mask)
        m = P(i,:) > beta;
        
        % Avoid empty feature subset
        if sum(m) == 0
            fitness(i) = -inf;
            continue;
        end
        
        % Extract selected features
        Omega_hat = Omega(:, m);
        
        % ----- Fitness Evaluation (Classifier-based) -----
        try
            mdl = fitcknn(Omega_hat, y, 'NumNeighbors', 3);
            cvmdl = crossval(mdl, 'KFold', 5);
            acc = 1 - kfoldLoss(cvmdl);
        catch
            acc = 0;
        end
        
        % Sparsity (feature reduction)
        sparsity = sum(m) / D;
        
        % Final Fitness (maximize)
        fitness(i) = gamma * acc + (1 - gamma) * (1 - sparsity);
    end
    
    %% Identify current best
    [Phi_best, idx] = max(fitness);
    p_best = P(idx, :);
    
    %% Update global best & stagnation
    if Phi_best > best_fit
        best_fit = Phi_best;
        best_sol = p_best;
        stagnation_cnt = 0;
    else
        stagnation_cnt = stagnation_cnt + 1;
    end
    
    %% Compute fitness spread (ΔΦ)
    Delta_Phi = max(fitness) - min(fitness);
    
    %% Store convergence history
    history(t) = best_fit;
    
    %% ===== THREE TERMINATION CRITERIA =====
    if (t >= T) || (stagnation_cnt >= Stag_max) || (Delta_Phi < epsilon)
        fprintf('FOA terminated at iteration %d\n', t);
        break;
    end
    
    %% Update fleas positions
    for i = 1:N
        
        j = randi(N);           % Random flea
        r = rand;               % Random number
        zeta = mean(fitness);   % Threshold
        
        if fitness(i) < zeta
            % Exploration phase
            P(i,:) = P(i,:) + r * (P(i,:) - P(j,:));
        else
            % Exploitation phase
            P(i,:) = P(i,:) + 0.5 * r * (best_sol - P(i,:));
        end
        
        % Boundary handling [0,1]
        P(i,:) = max(min(P(i,:),1),0);
    end
    
    %% Next iteration
    t = t + 1;
end

% Trim unused history
history = history(1:t);

end