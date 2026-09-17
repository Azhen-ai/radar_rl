function [delta_two,R_two] = delta_comp(Tar,R1,R2,Delta)
TarX = Tar(1);  TarY = Tar(2);
Tarr1 = sqrt((TarX-R1(1))^2+(TarY-R1(2))^2);
TarPhi1 = atan((TarY-R1(2))/(TarX-R1(1)));
if (TarX-R1(1))<0
    TarPhi1 = TarPhi1+pi;
end
Tarr2 = sqrt((TarX-R2(1))^2+(TarY-R2(2))^2);
TarPhi2 = atan((TarY-R2(2))/(TarX-R2(1)));
if (TarX-R2(1))<0
    TarPhi2 = TarPhi2+pi;
end
% 计算两个假目标在在统一直角坐标系下的坐标
False_1_r = Tarr1+Delta;
False_1_Phi = TarPhi1;
False_1_x = False_1_r*cos(False_1_Phi)+R1(1);
False_1_y = False_1_r*sin(False_1_Phi)+R1(2);
False_1 = [False_1_x,False_1_y]';
False_2_r = Tarr2+Delta;
False_2_Phi = TarPhi2;
False_2_x = False_2_r*cos(False_2_Phi)+R2(1);
False_2_y = False_2_r*sin(False_2_Phi)+R2(2);
False_2 = [False_2_x,False_2_y]';
% 计算两个假目标的位置差 delta_two
delta_two=False_1 - False_2;
% 计算位置差的误差协方差矩阵 R_two
T1 = [cos(False_1_Phi), -False_1_r*sin(False_1_Phi); sin(False_1_Phi), False_1_r*cos(False_1_Phi)];
RR1 = T1*diag([R1(3).^2,R1(4).^2])*T1';
T2 = [cos(False_2_Phi), -False_2_r*sin(False_2_Phi); sin(False_2_Phi), False_2_r*cos(False_2_Phi)];
RR2 = T2*diag([R2(3).^2,R2(4).^2])*T2';
R_two = RR1 + RR2;


