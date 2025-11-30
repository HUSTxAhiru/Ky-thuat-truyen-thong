clear; clc; close all;

%% --- CẤU HÌNH BÀI TOÁN ---
N_BS = 3;           % Số trạm phát sóng
N_Users = 100;      % Số lượng người dùng
R_coverage = 10;    % Bán kính phủ sóng của mỗi trạm
Area_size = 50;     % Khu vực 0~50
D_min = 8;          % Khoảng cách tối thiểu giữa các BS
w1 = 1.0; w2 = 0.1; % Trọng số
PENALTY = 1000;     % Hệ số phạt

% Tạo vị trí người dùng ngẫu nhiên
user_positions = rand(N_Users, 2) * Area_size;

%% ===== HÀM FITNESS =====
fitness_function = @(position) fitness_eval(position, user_positions, ...
    R_coverage, Area_size, D_min, w1, w2, PENALTY);

%% --- THIẾT LẬP GWO ---
dim = N_BS * 2;
lb = 0;
ub = Area_size;

search_agents_no = 20;
max_iter = 100;

%% --- CHẠY GWO ---
[best_positions, best_score, convergence_curve] = grey_wolf_optimizer(...
    fitness_function, lb, ub, dim, search_agents_no, max_iter);

fprintf("\n=== KẾT QUẢ TỐI ƯU ===\n");
fprintf("Best Fitness: %.4f\n", best_score);
disp("Best BS Positions:");
disp(reshape(best_positions, [], 2));

%% --- TRỰC QUAN HÓA ---
figure;
subplot(1,2,1);
plot(convergence_curve, 'LineWidth', 2);
title('Biểu Đồ Hội Tụ - GWO');
xlabel('Iteration'); ylabel('Objective Value'); grid on;

subplot(1,2,2);
best_bs = reshape(best_positions, [], 2);

scatter(user_positions(:,1), user_positions(:,2), 20, 'b', 'filled'); hold on;
scatter(best_bs(:,1), best_bs(:,2), 80, 'r', 's', 'filled');

for i = 1:size(best_bs,1)
    viscircles(best_bs(i,:), R_coverage, "Color","r","LineStyle","--");
end

xlim([0 Area_size]); ylim([0 Area_size]);
title('Vị Trí BS Tối Ưu và Người Dùng');
legend('Người dùng','BS tối ưu');
grid on; hold off;


%% ==============================================================
%% =============== CÁC HÀM PHỤ TRONG FILE =======================
%% ==============================================================

%% --- Hàm Tính Fitness ---
function fitness_value = fitness_eval(position, user_positions, ...
    R_coverage, Area_size, D_min, w1, w2, PENALTY)

bs_positions = reshape(position, [], 2);
total_penalty = 0;

% Ràng buộc 1: nằm trong khu vực
if any(bs_positions(:) < 0) || any(bs_positions(:) > Area_size)
    total_penalty = total_penalty + PENALTY;
end

% Ràng buộc 2: khoảng cách giữa các trạm
n = size(bs_positions,1);
for i = 1:n
    for j = i+1:n
        dist = norm(bs_positions(i,:) - bs_positions(j,:));
        if dist < D_min
            total_penalty = total_penalty + PENALTY;
        end
    end
end

% Tính coverage
coverage_count = 0;
for u = 1:size(user_positions,1)
    distances = vecnorm(bs_positions - user_positions(u,:), 2, 2);
    if min(distances) <= R_coverage
        coverage_count = coverage_count + 1;
    end
end

% Chi phí (khoảng cách tới gốc)
total_cost = sum(vecnorm(bs_positions, 2, 2));

fitness_value = w1 * coverage_count - w2 * total_cost - total_penalty;
end


%% --- THUẬT TOÁN GWO ---
function [alpha_pos, alpha_score, convergence_curve] = ...
    grey_wolf_optimizer(fitness_func, lb, ub, dim, search_agents_no, max_iter)

positions = lb + rand(search_agents_no, dim) * (ub - lb);

alpha_score = -inf; beta_score = -inf; delta_score = -inf;
alpha_pos = zeros(1,dim); beta_pos = zeros(1,dim); delta_pos = zeros(1,dim);

convergence_curve = zeros(1, max_iter);

for t = 1:max_iter
    for i = 1:search_agents_no
        
        fitness = fitness_func(positions(i,:));
        
        if fitness > alpha_score
            delta_score = beta_score; delta_pos = beta_pos;
            beta_score = alpha_score; beta_pos = alpha_pos;
            alpha_score = fitness; alpha_pos = positions(i,:);
        elseif fitness > beta_score
            delta_score = beta_score; delta_pos = beta_pos;
            beta_score = fitness; beta_pos = positions(i,:);
        elseif fitness > delta_score
            delta_score = fitness; delta_pos = positions(i,:);
        end
    end
    
    a = 2 - t * (2 / max_iter);
    
    for i = 1:search_agents_no
        for j = 1:dim
            r1 = rand(); r2 = rand();
            A1 = 2 * a * r1 - a;
            C1 = 2 * r2;
            D_alpha = abs(C1 * alpha_pos(j) - positions(i,j));
            X1 = alpha_pos(j) - A1 * D_alpha;

            r1 = rand(); r2 = rand();
            A2 = 2 * a * r1 - a;
            C2 = 2 * r2;
            D_beta = abs(C2 * beta_pos(j) - positions(i,j));
            X2 = beta_pos(j) - A2 * D_beta;

            r1 = rand(); r2 = rand();
            A3 = 2 * a * r1 - a;
            C3 = 2 * r2;
            D_delta = abs(C3 * delta_pos(j) - positions(i,j));
            X3 = delta_pos(j) - A3 * D_delta;

            positions(i,j) = (X1 + X2 + X3) / 3;

            if positions(i,j) < lb, positions(i,j) = lb; end
            if positions(i,j) > ub, positions(i,j) = ub; end
        end
    end
    
    convergence_curve(t) = alpha_score;
    fprintf("Iteration %d, Best Fitness = %.4f\n", t, alpha_score);
end
end
