If(!Exists(SimiLieInductorDataIncluded))
  Flag_3Dmodel = 1;
  Include "inductor_data.geo";
EndIf

If(!Flag_boolean)
  SetFactory("Built-in");
EndIf

Mesh.Binary = 0;
Mesh.MshFileVersion = 2.2;
Mesh.RecombineAll = 0;
Mesh.SubdivisionAlgorithm = 0;
Mesh.Smoothing = 0;
Mesh.Optimize = 0;

DefineConstant[
  Irms = {IA, Min 1, Max 4 * IA, Step 2,
    Name "Input/4Coil Parameters/0Current (rms) [A]", Highlight "AliceBlue"},
  NbWires = {Nw,
    Name "Input/4Coil Parameters/1Number of turns", Highlight "AliceBlue"},
  mur_fe = {2000., Min 100, Max 2000, Step 100,
    Name "Input/42Core relative permeability", Highlight "AliceBlue"},
  refinement_factor = {1, Min 1, Step 1,
    Name "Input/11Mesh control (Nbr of divisions)/4Refinement factor"}
];

jcoil = Sqrt[2] * Irms * NbWires / (wcoil * hcoil);
mu_fe = 4.e-7 * Pi * mur_fe;
COIL_X_POS = COIL + 2;
COIL_X_NEG = COIL + 3;
lc0 = wcoil / nn_wcore;
hcoil_div = refinement_factor * Ceil[hcoil / lc0];
DefineConstant[
  SimiLieJz = {jcoil,
    Name "Input/90SimiLie/0Coil current density magnitude z [A/m^2]", Highlight "Ivory"},
  SimiLieJxEndTurn = {jcoil,
    Name "Input/90SimiLie/7Coil end-turn current density magnitude x [A/m^2]", Highlight "Ivory"},
  SimiLieMuCore = {mu_fe,
    Name "Input/90SimiLie/1Core magnetic permeability [H/m]", Highlight "Ivory"},
  SimiLieECoreTag = {ECORE,
    Name "Input/90SimiLie/2E-core physical tag", Highlight "Ivory"},
  SimiLieICoreTag = {ICORE,
    Name "Input/90SimiLie/3I-core physical tag", Highlight "Ivory"},
  SimiLieCoilLeftTag = {COIL,
    Name "Input/90SimiLie/4Left coil physical tag", Highlight "Ivory"},
  SimiLieCoilRightTag = {COIL + 1,
    Name "Input/90SimiLie/5Right coil physical tag", Highlight "Ivory"},
  SimiLieAirGapTag = {AIRGAP,
    Name "Input/90SimiLie/6Air-gap physical tag", Highlight "Ivory"},
  SimiLieCoilXPositiveTag = {COIL_X_POS,
    Name "Input/90SimiLie/8Positive x end-turn physical tag", Highlight "Ivory"},
  SimiLieCoilXNegativeTag = {COIL_X_NEG,
    Name "Input/90SimiLie/9Negative x end-turn physical tag", Highlight "Ivory"}
];

x1 = wcoreE;

y0 = htot / 2 - hcoreE - ag - hcoreI;
y1 = htot / 2 - hcoreE - ag;
y2 = htot / 2 - hcoreE;
y3 = htot / 2 - hcoreE + hcoil;
y4 = htot / 2 - hcoreE + hcoil + wcoreE;

// Sweep concentric contours about the y axis. Each quadrant consists of
// the side leg, a quarter turn, and half of the straight end turn.
n = refinement_factor * nn_wcore;
// Match the 2*n sectors on each half end face. The triangles swept
// from the axis then have equal area on both sides of each corner,
// so a uniform axial field requires only the zero Fourier mode.
side = 2*n;
quarter = side + 2*n;
sectors = 4*quarter;
outer = refinement_factor * nn_ro;
rings = 3*n + outer;
axis = newp; Point(axis) = {0,-Rext,0};
For k In {0:sectors-1}
  quadrant = Floor(k / quarter);
  t = k - quadrant*quarter;
  If(quadrant == 1 || quadrant == 3)
    t = quarter - t;
  EndIf
  sx = (quadrant == 1 || quadrant == 2) ? -1 : 1;
  sz = quadrant >= 2 ? -1 : 1;
  a = Min(1,t/side);
  b = Min(1,Max(0,(t-side)/n));
  c = Max(0,(t-side-n)/n);
  // Distribute distinct nodes along the inner rectangular end face.
  xi = x1*(1-(b+c)/2); zi = Lz/2*a;
  dx = Cos(Pi/2*b); dz = Sin(Pi/2*b);
  xo = x1*(1-c) + wcoil*dx; zo = zi + wcoil*dz;
  xs = xo + wcoreE*dx; zs = zo + wcoreE*dz;
  theta = Atan2(zs,xs);
  For r In {1:rings}
    If(r <= n)
      x = xi*r/n; z = zi*r/n;
    ElseIf(r <= 2*n)
      x = xi + (xo-xi)*(r-n)/n; z = zi + (zo-zi)*(r-n)/n;
    ElseIf(r <= 3*n)
      x = xo + (xs-xo)*(r-2*n)/n; z = zo + (zs-zo)*(r-2*n)/n;
    Else
      x = xs + (Rext*Cos(theta)-xs)*(r-3*n)/outer;
      z = zs + (Rext*Sin(theta)-zs)*(r-3*n)/outer;
    EndIf
    p = newp; Point(p) = {sx*x,-Rext,sz*z};
    pointIds[] += p;
    prev = axis;
    If(r > 1)
      prev = pointIds[k*rings+r-2];
    EndIf
    l = newl; Line(l) = {prev,p}; radial[] += l;
  EndFor
EndFor
For k In {0:sectors-1}
  next = (k+1)%sectors;
  q = Floor(k/quarter);
  t = k-q*quarter;
  corner = q*quarter+side;
  If(q == 1 || q == 3)
    t = quarter-1-t;
    corner = (q+1)*quarter-side;
  EndIf
  segment[] += t;
  For r In {0:rings-1}
    i = k*rings+r; j = next*rings+r;
    l = newl;
    If(r == 2*n-1 && t >= side && t < side+n)
      Circle(l) = {pointIds[i],pointIds[corner*rings+n-1],pointIds[j]};
    ElseIf(r == rings-1)
      Circle(l) = {pointIds[i],axis,pointIds[j]};
    Else
      Line(l) = {pointIds[i],pointIds[j]};
    EndIf
    angular[] += l;
    loop = newll;
    If(r == 0)
      Curve Loop(loop) = {radial[i],l,-radial[j]};
    Else
      Curve Loop(loop) = {radial[i],l,-radial[j],-angular[i-1]};
    EndIf
    s = news; Plane Surface(s) = {loop}; surfaces[] += s;
    If(r > 0)
      Recombine Surface {s};
    EndIf
  EndFor
EndFor
Transfinite Curve {:} = 2;
Transfinite Surface {:};
heights[] = {-Rext,y0,y1,y2,y3,y4,Rext};
divisions[] = {outer,n,refinement_factor*nn_airgap,hcoil_div,n,outer};
Geometry.AutoCoherence = 0;
For layer In {0:5}
  out[] = Extrude {0, heights[layer+1]-heights[layer], 0} {
    Surface{surfaces[]}; Layers{divisions[layer]}; Recombine;
  };
  offset = 0;
  For k In {0:sectors-1}
    q = Floor(k/quarter);
    t = segment[k];
    For r In {0:rings-1}
      surfaces[k*rings+r] = out[offset];
      v = out[offset+1];
      offset += (r == 0 ? 5 : 6);
      inCore = (r < n || (r < 3*n && t < side));
      If(layer == 1 && inCore)
        icore_volumes[] += v;
      ElseIf(layer == 2 && r < n)
        airgap_volumes[] += v;
      ElseIf(layer == 3 && r >= n && r < 2*n)
        If(t < side)
          If(q == 1 || q == 2)
            coil_left_volumes[] += v;
          Else
            coil_right_volumes[] += v;
          EndIf
        ElseIf(q < 2)
          coil_x_positive_volumes[] += v;
        Else
          coil_x_negative_volumes[] += v;
        EndIf
      ElseIf((layer == 4 && inCore) || (layer == 3 && r < n) || ((layer == 2 || layer == 3) && r >= 2*n && r < 3*n && t < side))
        ecore_volumes[] += v;
      Else
        air_volumes[] += v;
      EndIf
    EndFor
  EndFor
EndFor
If(!Flag_boolean)
  Coherence;
EndIf
Physical Volume(ECORE) = {ecore_volumes[]};
Physical Volume(ICORE) = {icore_volumes[]};
Physical Volume(AIRGAP) = {airgap_volumes[]};
Physical Volume(COIL) = {coil_left_volumes[]};
Physical Volume(COIL + 1) = {coil_right_volumes[]};
Physical Volume(COIL_X_POS) = {coil_x_positive_volumes[]};
Physical Volume(COIL_X_NEG) = {coil_x_negative_volumes[]};
Physical Volume(AIR) = {air_volumes[]};
