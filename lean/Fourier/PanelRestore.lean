import Fourier.VirtualPanel

/-!
# Uncompressing the routed panel

The hit-table coordinate and the joint alternating character recover
every matching amplitude. This is an exact inverse on the character
sector. Applying the suffix to the restored output implements the
requested Young action with the entire virtual seed unchanged.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel.Colors
open Equiv Finset

variable {n k : ℕ} {ι R S : Type} (F : Colors n k ι)
  (L : Fin (n+k) → R) [Fintype ι]

def ordering (a : Mask n k) := (F.exists_order a).choose

def sign (a : Mask n k) : ℂ := ∏ i, ((Perm.sign (F.ordering a i) : ℤ) : ℂ)

def write (v : F.Record L → Label n → ℂ) : Space n k :=
  fun a => (F.sign a)⁻¹ • ((F.weight L (F.record L a) : ℂ)⁻¹ • v (F.record L a))

theorem sign_ne (a : Mask n k) : F.sign a ≠ 0 := by
  apply prod_ne_zero_iff.mpr
  intro i _
  exact Int.cast_ne_zero.mpr (Units.ne_zero _)

theorem write_read [Fintype R] [LinearOrder R] (inc : Monotone L)
    {z : Label (n+k) → ℂ} (hz : Horizontal L z) (alt : F.Alternating z) :
    F.write L (F.read L z) = reverse n k z := by
  funext a
  let p := F.ordering a
  have h : F.Ordered (rename (F.relabel p) a) := (F.exists_order a).choose_spec
  have e := F.read_at L inc hz h
  rw [record_rename,character (F.fixed p) (F.joint alt p)] at e
  rw [write,e,inv_smul_smul₀ (Complex.ofReal_ne_zero.mpr (F.weight_pos L _).ne')]
  exact inv_smul_smul₀ (F.sign_ne a) _

omit [Fintype ι] in
theorem alternating_left {z : Label (n+k) → ℂ} (alt : F.Alternating z) (g : GroupN (n+k)) :
    F.Alternating (left g z) := by
  intro i p
  rw [commute,alt i p]
  funext l
  simp only [left,Pi.smul_apply,smul_eq_mul,Finset.mul_sum,mul_left_comm]

variable {L : Fin (n+k) → R} {D : Fin (n+k) → S} {P : Plan (n+k)}
  (G : Bands L P) (u : Reorder L D P.perm)

/-- The only operation on the active space is a stable exchange.
Neither matching nor virtual Young coordinates occur in the circuit map. -/
def central (v : F.Record L → Label n → ℂ) (U : F.Record D) :=
  let T := (F.reindex u).symm U
  ((-1 : ℂ) ^ F.parity G T) • left (F.activePlan G T).perm (v T)

variable [Fintype S] [LinearOrder S]

theorem central_eq {z : Label (n+k) → ℂ} (hz : Horizontal L z) (alt : F.Alternating z)
    (out : Monotone D) :
    F.central G u (F.read L z) = F.read D (left P.perm z) := by
  funext U
  obtain ⟨T,rfl⟩ := (F.reindex u).surjective U
  rw [central,Equiv.symm_apply_apply,F.table_action G T hz alt out u]

theorem restore {z : Label (n+k) → ℂ} (hz : Horizontal L z) (alt : F.Alternating z)
    (out : Monotone D) :
    F.write D (F.central G u (F.read L z)) = reverse n k (left P.perm z) := by
  rw [central_eq _ _ _ hz alt out]
  exact F.write_read D out (u.positive hz) (F.alternating_left alt P.perm)

theorem cancel_compressed {z : Label (n+k) → ℂ} (hz : Horizontal L z) (alt : F.Alternating z)
    (out : Monotone D) :
    suffix n k (F.write D (F.central G u (F.read L z))) = left P.perm z := by
  rw [F.restore G u hz alt out,suffix_reverse]

end Fourier.Young.Cut.Panel.Colors

namespace Fourier.Young.Cut.Panel.Series
open RectangleSchedule.Geometry

variable {n k q r : ℕ} {R S : Type}
  (X : Series (n+k) r) (V : Series (n+k) q) (start : V.cut 0 = n)
  {L : Fin (n+k) → R} (inside : X.Within L)
  (pos : ∀ i < r, X.sign i = .horizontal) (neg : ∀ i < q, V.sign i = .vertical)

include inside pos neg in
theorem restored [Fintype S] [LinearOrder S] {D : Fin (n+k) → S}
    (out : Monotone D) {P : Plan (n+k)} (G : Bands L P) (u : Reorder L D P.perm)
    (z w : Root) :
    let F := V.colors start
    suffix n k (F.write D (F.central G u (F.read L (X.pair V z w)))) =
      V.seed w (X.moved P.perm z) :=
  ((V.colors start).cancel_compressed G u (X.horizontal V inside pos z w)
    (V.alternating start neg _ _) out).trans (X.seed_motion V P.perm z w)

end Fourier.Young.Cut.Panel.Series
