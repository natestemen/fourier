import Fourier.StaircaseParticleBatch

/-!
# Separate the rounded table from the synthesis error

Rounded one-lane launches only have to approximate the exact amplitudes
on the corresponding source columns. Their other columns still enter
the joint launch implementation. Bounding the action on each side of
the walk separately avoids a precision assumption on invalid addresses.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Particle
open FiniteExterior Exterior Exterior.Batch Exterior.Padding Amplification CliffordT

variable {Ω X Y T : Type} [Fintype Ω] [Fintype X] [Fintype Y] [Fintype T]
    [LinearOrder Ω] [LinearOrder X] [LinearOrder Y] {k q N : ℕ}
    {σ ξ : ℝ}

def active (x : Space (Alphabet N Y)) : Space Y :=
  WithLp.toLp 2 fun i => x (real N i)

omit [LinearOrder Y] in
theorem norm_parts (x : Space (Alphabet N Y)) :
    ‖x‖^2 = ∑ i : Fin N, ‖x (toLex (.inl i))‖^2 + ‖active x‖^2 := by
  rw [EuclideanSpace.norm_sq_eq,← Equiv.sum_comp toLex,Fintype.sum_sum_type,
    EuclideanSpace.norm_sq_eq]
  rfl

omit [LinearOrder Y] in
theorem active_le (x : Space (Alphabet N Y)) : ‖active x‖ ≤ ‖x‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [norm_parts x]
  exact le_add_of_nonneg_left (Finset.sum_nonneg fun _ _ => sq_nonneg _)

omit [LinearOrder Ω] [Fintype Ω] in
theorem at_live (U : Matrix Ω Y ℂ) (x : Space (Alphabet N Y)) (y : Ω) :
    (extend N U).toEuclideanLin x (real N y) = U.toEuclideanLin (active x) y := by
  simp only [Matrix.toEuclideanLin,Matrix.toLpLin_apply,Matrix.mulVec,dotProduct,WithLp.ofLp_toLp]
  rw [← Equiv.sum_comp toLex,Fintype.sum_sum_type]
  simp [extend,active,real]

omit [LinearOrder Ω] [Fintype Ω] in
theorem at_dummy (U : Matrix Ω Y ℂ) (x : Space (Alphabet N Y)) (i : Fin N) :
    (extend N U).toEuclideanLin x (toLex (.inl i)) = x (toLex (.inl i)) := by
  simp only [Matrix.toEuclideanLin,Matrix.toLpLin_apply,Matrix.mulVec,dotProduct,WithLp.ofLp_toLp]
  rw [← Equiv.sum_comp toLex,Fintype.sum_sum_type]
  simp [extend,Matrix.one_apply,ite_mul]

omit [LinearOrder Ω] in
theorem padded_error {U V : Matrix Ω Y ℂ} (hξ : 0 ≤ ξ)
    (h : ∀ x, dist (U.toEuclideanLin x) (V.toEuclideanLin x) ≤ ξ * ‖x‖)
    (x : Space (Alphabet N Y)) :
    dist ((extend N U).toEuclideanLin x) ((extend N V).toEuclideanLin x) ≤ ξ*‖x‖ := by
  apply le_trans _ ((h (active x)).trans (mul_le_mul_of_nonneg_left (active_le x) hξ))
  rw [dist_eq_norm_sub,dist_eq_norm_sub]
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  have e : active ((extend N U).toEuclideanLin x - (extend N V).toEuclideanLin x) =
      U.toEuclideanLin (active x) - V.toEuclideanLin (active x) := by
    ext y
    simp only [active,WithLp.ofLp_toLp,PiLp.sub_apply,at_live]
  rw [norm_parts,e]
  simp [at_dummy]

variable {R L : Op Ω} {E D : Matrix Ω Y ℂ} {F H : Matrix Ω X ℂ}
    (hr : Rᴴ * R = 1) (hl : Lᴴ * L = 1) (he : Eᴴ * E = 1) (hf : Fᴴ * F = 1)
    (hd : Dᴴ * D = 1) (hh : Hᴴ * H = 1)

private theorem ideal (p : Plan) {A : Matrix X Y ℂ} (ha : Aᴴ * A = 1)
    (cross : Hᴴ * D = (Real.sin (Fmm.angle p) : ℂ) • A) (x : Space Y) :
    walk (Fmm.iso D hd) (Fmm.iso H hh) x p.rounds = Fmm.iso H hh (A.toEuclideanLin x) := by
  have idIso : (1 : Op Ω)ᴴ * 1 = 1 := by simp
  have eq := transfer idIso idIso hd hh p ha (by simpa using cross)
  rw [finalMatrix,Matrix.conjTranspose_one,Matrix.one_mul] at eq
  have h := layers_walk idIso idIso hd hh p.rounds x
  rw [eq,Exterior.apply_mul] at h
  simpa only [Matrix.one_mul] using h.symm

private theorem close_columns {C D : Matrix Ω Y ℂ} (hc : Cᴴ * C = 1) (hd : Dᴴ * D = 1)
    (hξ : 0 ≤ ξ)
    (err : ∀ x, dist (C.toEuclideanLin x) (D.toEuclideanLin x) ≤ ξ*‖x‖) :
    ‖(Fmm.iso C hc).toContinuousLinearMap - (Fmm.iso D hd).toContinuousLinearMap‖ ≤ ξ := by
  refine ContinuousLinearMap.opNorm_le_bound _ hξ fun x => ?_
  exact (dist_eq_norm_sub _ _).symm.trans_le (err x)

include hr hl he hf hd hh in
theorem rounded (p : Plan) {A : Matrix X Y ℂ} (ha : Aᴴ * A = 1)
    (cross : Hᴴ * D = (Real.sin (Fmm.angle p) : ℂ) • A) (hξ : 0 ≤ ξ)
    (er : ∀ x, dist ((R*E).toEuclideanLin x) (D.toEuclideanLin x) ≤ ξ*‖x‖)
    (el : ∀ x, dist ((L*F).toEuclideanLin x) (H.toEuclideanLin x) ≤ ξ*‖x‖)
    (x : Space Y) :
    dist ((finalMatrix R L E F p.rounds * E).toEuclideanLin x)
      ((F * A).toEuclideanLin x) ≤ (8*(p.rounds:ℝ)+2)*ξ*‖x‖ := by
  have e := walk_error (A := Fmm.iso _ (product_iso hr he)) (B := Fmm.iso _ hd)
    (J := Fmm.iso _ (product_iso hl hf)) (K := Fmm.iso _ hh)
    (close_columns (product_iso hr he) hd hξ er)
    (close_columns (product_iso hl hf) hh hξ el) x p.rounds
  rw [ideal hd hh p ha cross] at e
  have b := el (A.toEuclideanLin x)
  rw [norm_of_columns ha,dist_comm] at b
  have eq : L * (finalMatrix R L E F p.rounds * E) = layers R L E F p.rounds * E := by
    rw [finalMatrix,← Matrix.mul_assoc,← Matrix.mul_assoc,mul_eq_one_comm.mp hl,Matrix.one_mul]
  rw [← (Fmm.iso _ hl).isometry.dist_eq]
  change dist (L.toEuclideanLin _) (L.toEuclideanLin _) ≤ _
  rw [← apply_mul,← apply_mul,eq,← Matrix.mul_assoc,apply_mul (L*F),layers_walk hr hl he hf]
  exact (dist_triangle _ _ _).trans ((add_le_add e b).trans_eq (by ring))

variable {w : Packet q} {J : Port T k q (Alphabet N Ω)}

include hd hh in
theorem Packet.Implements.rounded_live (v : w.Implements J R L E F σ)
    (p : Plan) {A : Matrix X Y ℂ} (ha : Aᴴ * A = 1)
    (cross : Hᴴ * D = (Real.sin (Fmm.angle p) : ℂ) • A) (hξ : 0 ≤ ξ)
    (er : ∀ x, dist ((R*E).toEuclideanLin x) (D.toEuclideanLin x) ≤ ξ*‖x‖)
    (el : ∀ x, dist ((L*F).toEuclideanLin x) (H.toEuclideanLin x) ≤ ξ*‖x‖)
    {I : Port T k q (Alphabet N Y)} {O : Port T k q (Alphabet N X)}
    (src : ∀ z, I z = J (action (extend N E) z))
    (dst : ∀ z, O z = J (action (extend N F) z)) :
    Runs I O (w.program p.rounds) (extend N A)
      (p.launches*σ + k*((8*(p.rounds:ℝ)+2)*ξ)) := by
  have raw : Runs I J (w.program p.rounds) (extend N (finalMatrix R L E F p.rounds * E))
      (p.launches*σ) := by
    intro z
    rw [← padded_mul,Batch.compose,src]
    simpa only [Batch.norm (Padding.columns _ v.he)] using
      v.full p (action (extend N E) z)
  have hfwd : (finalMatrix R L E F p.rounds)ᴴ * finalMatrix R L E F p.rounds = 1 :=
    product_iso (inverse_iso v.hl) (layers_iso v.hr v.hl v.he v.hf _)
  have bound := raw.compare (Padding.columns _ (product_iso hfwd v.he))
    (Padding.columns (N := N) _ (product_iso v.hf ha)) (by positivity)
    (padded_error (by positivity) (rounded v.hr v.hl v.he v.hf hd hh p ha cross hξ er el))
  intro z
  rw [dst,← Batch.compose,padded_mul]
  exact bound z

end Fourier.Staircase.Particle
