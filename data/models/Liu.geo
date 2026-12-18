//+
SetFactory("OpenCASCADE");
//+
Point(1) = {0, -15, 0, 1.0};
//+
Point(2) = {1800, -15, 0, 1.0};
//+
Point(3) = {2100, 15, 0, 1.0};
//+
Point(4) = {3900, 15, 0, 1.0};
//+
Point(5) = {0, 45, 0, 1.0};
//+
Point(6) = {1200, 45, 0, 1.0};
//+
Point(7) = {1800, 45, 0, 1.0};
//+
Point(8) = {2100, 45, 0, 1.0};
//+
Point(9) = {2700, 45, 0, 1.0};
//+
Point(10) = {3900, 45, 0, 1.0};
//+
Line(1) = {1, 2};
//+
Line(2) = {2, 3};
//+
Line(3) = {3, 4};
//+
Line(4) = {1, 5};
//+
Line(5) = {4, 10};
//+
Line(6) = {5, 6};
//+
Line(7) = {6, 7};
//+
Line(8) = {7, 8};
//+
Line(9) = {8, 9};
//+
Line(10) = {9, 10};
//+
Curve Loop(1) = {4, 6, 7, 8, 9, 10, -5, -3, -2, -1};
//+
Surface(1) = {1};
//+
Physical Curve("inlet") = {4};
//+
Physical Curve("outlet") = {5};
//+
Physical Curve("bottom") = {1, 2, 3};
//+
Physical Curve("damping_in") = {6};
//+
Physical Curve("damping_out") = {10};
//+
Physical Curve("free_surface") = {7, 9};
//+
Physical Curve("beam") = {8};
//+
Physical Surface("water") = {1};
//+
Transfinite Curve {8} = 50 Using Progression 1;
//+
Transfinite Curve {6, 10} = 200 Using Progression 1;
//+
Transfinite Curve {7, 9} = 100 Using Progression 1;
//+
Transfinite Curve {2} = 25 Using Progression 1;
//+
Transfinite Curve {4} = 10 Using Progression 1;
//+
Transfinite Curve {5} = 5 Using Progression 1;
//+
Transfinite Curve {1, 3} = 150 Using Progression 1;
