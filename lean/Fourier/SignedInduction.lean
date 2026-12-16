import Fourier.PieriProjection
import Fourier.StripUniqueness

/-!
# A column recurrence for global signed induction

Fix a permutation of the processed positions. A star extends it by a
fixed point. An old letter also shifts the signed suffix to its left.
The equations below hold on every penultimate branch as vector identities.
Character uniqueness removes the need for intermediate projections.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.SignedInduction
open Contents Strip PieriDetour PieriProjection StripSeed

variable {m n h : ℕ} {s : Orientation} {κ : Shape m} {L : Shape (m+1)}
  {ν : Shape n} {μ : Shape (n+1)} {a b : Cell}

def column (v : Valid s κ.val ν.val) (len : n = m+h) (T : Tableau κ) (p : GroupN n) :
    Tableau ν → ℝ :=
  normalization κ.val ν.val • ((representation n).rep ν p *ᵥ vector v len T)

def starStep (v : Valid s κ.val ν.val) (w : Valid s κ.val μ.val)
    (f : Adds ν.val μ.val b) : PieriEvent s :=
  ⟨κ.val,κ.val,ν.val,μ.val,none,b,rfl,f,v,w⟩

def oldStep (v : Valid s κ.val ν.val) (w : Valid s L.val μ.val)
    (e : Adds κ.val L.val a) (f : Adds ν.val μ.val b) : PieriEvent s :=
  ⟨κ.val,L.val,ν.val,μ.val,some a,b,e,f,v,w⟩

theorem star_scale (v : Valid s κ.val ν.val) (w : Valid s κ.val μ.val)
    (f : Adds ν.val μ.val b) (len : n = m+h) (T : Tableau κ) :
    normalization κ.val μ.val / normalization κ.val ν.val *
      PieriEvent.starOverlap v w f len T = (starStep v w f).coeff := by
  have eq : n - m = h := by omega
  subst h
  rcases κ with ⟨K,hK⟩
  rcases ν with ⟨N,hN⟩
  rcases μ with ⟨M,hM⟩
  subst m n
  exact (starStep (κ := ⟨K,rfl⟩) (ν := ⟨N,rfl⟩) (μ := ⟨M,hM⟩) v w f).element_eq T

theorem old_scale (v : Valid s κ.val ν.val) (w : Valid s L.val μ.val)
    (e : Adds κ.val L.val a) (f : Adds ν.val μ.val b) (len : n = m+h) (T : Tableau κ) :
    normalization L.val μ.val / normalization κ.val ν.val *
      PieriEvent.oldOverlap v w e f len T = (oldStep v w e f).coeff := by
  have eq : n - m = h := by omega
  subst h
  rcases κ with ⟨K,hK⟩
  rcases ν with ⟨N,hN⟩
  rcases μ with ⟨M,hM⟩
  rcases L with ⟨D,hD⟩
  subst m n
  exact (oldStep (κ := ⟨K,rfl⟩) (ν := ⟨N,rfl⟩) (L := ⟨D,hD⟩) (μ := ⟨M,hM⟩) v w e f).element_eq T

theorem star_project (v : Valid s κ.val ν.val) (w : Valid s κ.val μ.val)
    (f : Adds ν.val μ.val b) (len : n = m+h) (T : Tableau κ) :
    branch f.le (vector w (show n+1 = m+(h+1) by rw [len, Nat.add_assoc]) T) =
      PieriEvent.starOverlap v w f len T • vector v len T := by
  have hlen : n+1 = m+(h+1) := by omega
  have he := vector_projection v len T _ (star_prefix f.le w hlen T) (star_signed f.le w hlen T)
  rw [branch_overlap v len T f] at he
  exact he

theorem old_project (v : Valid s κ.val ν.val) (w : Valid s L.val μ.val)
    (e : Adds κ.val L.val a) (f : Adds ν.val μ.val b) (len : n = m+h) (T : Tableau κ) :
    branch f.le (moved w e len T) = PieriEvent.oldOverlap v w e f len T • vector v len T := by
  have he := vector_projection v len T _ (old_prefix f.le w e len T) (old_signed f.le w e len T)
  rw [branch_overlap v len T f] at he
  exact he

theorem branch_smul (e : ν.val ≤ μ.val) (c : ℝ) (F : Tableau μ → ℝ) :
    branch e (c • F) = c • branch e F := rfl

theorem star_recurrence (v : Valid s κ.val ν.val) (w : Valid s κ.val μ.val)
    (f : Adds ν.val μ.val b) (len : n = m+h) (T : Tableau κ) (p : GroupN n) :
    branch f.le (column w (show n+1 = m+(h+1) by rw [len, Nat.add_assoc]) T (fixLast p)) =
      (starStep v w f).coeff • column v len T p := by
  unfold column
  rw [branch_smul]
  rw [branch_action, star_project v w f len T, Matrix.mulVec_smul, smul_smul,
    smul_smul, ← star_scale v w f len T]
  congr 1
  have hn := (normalization_pos v.le).ne'
  field_simp

theorem old_recurrence (v : Valid s κ.val ν.val) (w : Valid s L.val μ.val)
    (e : Adds κ.val L.val a) (f : Adds ν.val μ.val b) (len : n = m+h)
    (T : Tableau κ) (p : GroupN n) :
    branch f.le (column w (show n+1=m+1+h by omega) (addLast e.le T)
      (fixLast p * PieriMove.move ⟨m,by omega⟩)) =
      (oldStep v w e f).coeff • column v len T p := by
  unfold column
  rw [(representation _).mul, ← Matrix.mulVec_mulVec]
  change normalization L.val μ.val • branch f.le
    ((representation _).rep μ (fixLast p) *ᵥ moved w e len T) = _
  rw [branch_action, old_project v w e f len T, Matrix.mulVec_smul, smul_smul,
    smul_smul, ← old_scale v w e f len T]
  congr 1
  have hn := (normalization_pos v.le).ne'
  field_simp

theorem star_zero (bad : ¬ Valid s κ.val ν.val) (w : Valid s κ.val μ.val)
    (f : Adds ν.val μ.val b) (len : n = m+h) (T : Tableau κ) (p : GroupN n) :
    branch f.le (column w (show n+1 = m+(h+1) by rw [len, Nat.add_assoc]) T (fixLast p)) = 0 := by
  have hlen : n+1 = m+(h+1) := by omega
  unfold column
  rw [branch_smul]
  rw [branch_action, zero_of_invalid len (star_prefix f.le w hlen T)
    (star_signed f.le w hlen T) bad, Matrix.mulVec_zero, smul_zero]

theorem old_zero (bad : ¬ Valid s κ.val ν.val) (w : Valid s L.val μ.val)
    (e : Adds κ.val L.val a) (f : Adds ν.val μ.val b) (len : n = m+h)
    (T : Tableau κ) (p : GroupN n) :
    branch f.le (column w (show n+1=m+1+h by omega) (addLast e.le T)
      (fixLast p * PieriMove.move ⟨m,by omega⟩)) = 0 := by
  unfold column
  rw [(representation _).mul, ← Matrix.mulVec_mulVec]
  change normalization L.val μ.val • branch f.le
    ((representation _).rep μ (fixLast p) *ᵥ moved w e len T) = _
  rw [branch_action, zero_of_invalid len (old_prefix f.le w e len T)
    (old_signed f.le w e len T) bad, Matrix.mulVec_zero, smul_zero]

end Fourier.Young.SignedInduction
