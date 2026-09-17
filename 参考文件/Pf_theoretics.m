% 计算被欺骗概率的理论值 Pf_th
function Pf_th = Pf_theoretics(Tar,R1,R2,Delta,thresh)
% 计算被欺骗概率的理论值 Pf_th
% Tar=[x,y]为真目标的坐标
% R1=[x,y,Er,Ephi]为雷达1的坐标，及测距、测角误差，R1是雷达2的参数
% Delta为假目标的延迟距离
% thresh为设为真目标进行他方检验的检验门限
[delta_two,R_two] = delta_comp(Tar,R1,R2,Delta);
Error_x = sqrt(R_two(1,1));
Error_y = sqrt(R_two(2,2));
row = R_two(1,2)/(Error_x*Error_y);
% 二维联合概率密度函数
% % fun_string_head1 = 1/(2*pi*Error_x*Error_y*sqrt(1-row^2));
% % fun_string_head2 = -1/(2*(1-row^2));
% % fun_string =  @(x,y)(fun_string_head1) .*exp( (fun_string_head2) .*(((x-( (delta_two(1)) ))/ (Error_x) ).^2-2.*( (row) ).*(x-( (delta_two(1)) )).*(y-( (delta_two(2)) ))/ (Error_x) / (Error_y)  + ((y-( (delta_two(2)) ))/ (Error_y) ).^2));
% % fun =fun_string;
% % xlower_string = @(y)(Error_x) .*(-sqrt((( (thresh) )-(y/( (Error_y) )).^2).*(1-( (row) ).^2))+( (row) ).*y/( (Error_y) ));
% % xlower = xlower_string;
% % xupper_string =  @(y)(Error_x) .*(sqrt((( (thresh) )-(y/( (Error_y) )).^2).*(1-( (row) ).^2))+( (row) ).*y/( (Error_y) ));
% % xupper =xupper_string;
% % Pf_th = quad2d(fun,-Error_y*sqrt(thresh),Error_y*sqrt(thresh),xlower,xupper);%,1e-4);
% f = inline('exp(-x.^2/2).*sin(x.^2+y)','x','y');
% xlower = inline('-sqrt(1-y.^2)','y'); xupper = inline('sqrt(1-y.^2)','y');
% Q = quad2dggen(f,xlower,xupper,-1,1,1e-4)
%%
% % 二维联合概率密度函数
fun_string_head1 = 1/(2*pi*Error_x*Error_y*sqrt(1-row^2));
fun_string_head2 = -1/(2*(1-row^2));
fun_string = [ num2str(fun_string_head1) '.*exp(' num2str(fun_string_head2) '.*(((x-(' num2str(delta_two(1)) '))/' num2str(Error_x) ').^2-2.*(' num2str(row) ').*(x-(' num2str(delta_two(1)) ')).*(y-(' num2str(delta_two(2)) '))/' num2str(Error_x) '/' num2str(Error_y) ' + ((y-(' num2str(delta_two(2)) '))/' num2str(Error_y) ').^2))'];
fun = inline(fun_string,'x','y');
xlower_string = [num2str(Error_x) '.*(-sqrt(((' num2str(thresh) ')-(y/(' num2str(Error_y) ')).^2).*(1-(' num2str(row) ').^2))+(' num2str(row) ').*y/(' num2str(Error_y) '))'];
xlower = inline(xlower_string,'y');
xupper_string = [num2str(Error_x) '.*(sqrt(((' num2str(thresh) ')-(y/(' num2str(Error_y) ')).^2).*(1-(' num2str(row) ').^2))+(' num2str(row) ').*y/(' num2str(Error_y) '))'];
xupper = inline(xupper_string,'y');
Pf_th = quad2dggen(fun,xlower,xupper,-Error_y*sqrt(thresh),Error_y*sqrt(thresh),1e-4);
%%
end
