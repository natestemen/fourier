import Fourier.StaircaseCauchyStar

/-!
# Both launches and the complete amplified transfer

Only the installed classical tables and their basis loading rule
remain at this interface. There are no single-particle matrix or
superposition-error hypotheses.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Synthesis Fmm.Shared
open Particle.Tagged (guarded data view bank)
open Fmm.Square.Pulse (atLabel isometry)
namespace Star
open Particle.Tagged (tests fired aligned device synthesis estimate arithmetic_nn)
open Particle (product_iso aligned_port)
open CliffordT.Antisym (Acts)

variable {a : Plan} {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    [LinearOrder (Option Y)] (S : Strict a X Y)

def guardedData : Strict (guarded a) X Y :=
  ⟨S.x,S.y,S.a,S.b,S.x_grid,S.y_grid,S.x_inj,S.y_inj,S.disjoint,S.card,
    S.cap.trans a.covered,S.a_pos,S.b_pos,S.a_sq,S.b_sq⟩

include S in
omit [LinearOrder (Option Y)] in
theorem same : Fintype.card (Option Y) = Fintype.card X :=
  Fintype.card_option.trans S.card.symm

include S in
omit [LinearOrder (Option Y)] in
theorem cap : Fintype.card (Option Y) ≤ a.K := (same S).trans_le S.cap

def columns := Address.light S.cap (guardedData S) * Fmm.uniform (guarded a) (guardedData S).geom.right
def rows := Address.light S.cap (guardedData S) * Fmm.uniform (guarded a) (guardedData S).geom.left

omit [LinearOrder (Option Y)] in
theorem overlap :
    (rows S)ᴴ * columns S = (Real.sin (Fmm.angle a) : ℂ) • S.geom.matrix := by
  rw [rows,columns,Matrix.conjTranspose_mul,Matrix.mul_assoc,← Matrix.mul_assoc (Address.light _ _)ᴴ,
    Address.light_iso,Matrix.one_mul]
  ext i j
  rw [Fmm.uniform_mul,Matrix.smul_apply]
  simp only [Geometry.packet_overlap,Finset.sum_ite_eq,Finset.mem_univ,if_true,
    Geometry.matrix,Matrix.of_apply,smul_eq_mul,← Complex.ofReal_mul]
  unfold Fmm.scale
  have := Fmm.J_pos (guarded a)
  congr 1
  field_simp
  rfl

variable {m q : ℕ} (M : MachineAt a m) (K : Routine)
    (enough : m + scratch (guarded a) ≤ q)
    (fit : data a ≤ q) (prep : Circuit q) (B D : TableAt a m)
    {R C : Dictionary (h (guarded a)) (guarded a).d}

def pulses := (device a fit (launch M K enough prep B true)
  (launch M K enough prep D false)).particles

set_option maxHeartbeats 400000 in
theorem acts (tab : Loaded (guardedData S) R C) (res : Resident M.C M.E R C)
    (br : M.Mounted B (pair S.cap (same S) true (guardedData S).colLabel))
    (bl : M.Mounted D (pair S.cap (I := X) rfl false (guardedData S).rowLabel))
    (boot : setup M enough fit S.cap prep) :
    Acts a fit (cap S) S.cap (pulses M K enough fit prep B D) S.geom.matrix := by
  let w := Address.wires a
  let U := Address.restrict a S.cap true R C (same S) (guardedData S).colLabel
  let V := Address.restrict a S.cap false R C (I := X) rfl (guardedData S).rowLabel
  have ur := runs M K enough fit S.cap prep B (same S) true _ R C res br boot
  have vl := runs M K enough fit S.cap prep D (I := X) rfl false _ R C res bl boot
  have orth := (guardedData S).orthogonal.1
  have hs := Address.light_iso S.cap (guardedData S)
  have hd : (columns S)ᴴ * columns S = 1 :=
    product_iso hs (Fmm.uniform_iso _ ((guardedData S).geom.right_dot orth))
  have hh : (rows S)ᴴ * rows S = 1 :=
    product_iso hs (Fmm.uniform_iso _ (guardedData S).geom.left_dot)
  have er := Address.right S.cap (M.C.layer M.E (w.route true) true M.small) tab (same S) rfl
  have el := Address.left S.cap (M.C.layer M.E (w.route false) false M.small) tab rfl rfl
  have orth' := S.orthogonal.1
  have dec : (inferInstance : DecidableEq (Option Y)) =
      (inferInstance : LinearOrder (Option Y)).toDecidableEq := Subsingleton.elim _ _
  let eye (d : DecidableEq (Option Y)) : Matrix (Option Y) (Option Y) ℂ :=
    letI := d
    1
  have ho := orth'.trans (congrArg eye dec)
  have hd' := hd.trans (congrArg eye dec)
  letI : DecidableEq (Option Y) := (inferInstance : LinearOrder (Option Y)).toDecidableEq
  have v : (device a fit (launch M K enough prep B true)
      (launch M K enough prep D false)).packet.Implements (view fit S.cap) U V
      (atLabel (Particle.Tagged.source a (same S))) (atLabel (Particle.Tagged.source a (X := X) rfl)) (synthesis a) :=
    ⟨Address.unitary _ _ _ _ _ _ _,Address.unitary _ _ _ _ _ _ _,
      isometry _ (Particle.Tagged.source a (same S)).injective,isometry _ (Particle.Tagged.source a rfl).injective,
      ur,vl,(tests a false).padded _ fit fit _ false (fired a S.cap (same S) false),
      (tests a true).padded _ fit fit _ true (fired a S.cap (X := X) rfl true)⟩
  have e := v.rounded_live hd' hh a ho (overlap S) (arithmetic_nn a) er el
    (I := Antisym.tuples fit (Antisym.labels a (cap S)))
    (O := Antisym.tuples fit (Antisym.labels a S.cap))
    (aligned_port a fit fit (bank a S.cap) (cap S) _ (aligned a S.cap (same S) (cap S) fit))
    (aligned_port a fit fit (bank a S.cap) S.cap _ (aligned a S.cap rfl S.cap fit))
  exact e.weaken (estimate a)

end Star
end Fourier.Staircase.Cauchy
