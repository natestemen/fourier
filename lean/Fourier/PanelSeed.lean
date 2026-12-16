import Fourier.OpenInner
import Fourier.PanelTableAction

/-!
# Character of a complete virtual strip chain

Appending a normalized strip respects the prefix Young action and
gives the specified character on the new band. Thus every strip in
the chain has its own character, with an arbitrary incoming vector
and all later strips retained coherently.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Cut.Panel
open Contents Strip StripSeed DiagramWindow Equiv RectangleSchedule
open RectangleSchedule.Geometry RectangleSchedule.Edge

variable {m n h k d : ℕ} {s : Orientation} {A : Shape m} {B : Shape n}

def acts (D : Shape n) (p : GroupN n) (w : Tableau D → ℂ) (Y : Tableau D) :=
  ∑ Z, ((representation _).rep D p Y Z : ℂ) * w Z

section
open Prefix
variable {B : Shape (m+k)} {D : Shape m} (v : Valid s A.val B.val)
  (w : Tableau A → ℂ)

private theorem attach_zero (r : Prefix.Path D k B) (Y : Tableau D) (ne : D ≠ A) :
    ColumnInput.extend rfl v w (r.attach Y) = 0 := by
  apply Finset.sum_eq_zero
  intro T _
  by_cases z : vector v rfl T (r.attach Y) = 0
  · simp [z]
  have eq := (SignedInduction.take_eq _ (Nat.le_add_right m k) Y (attach_extends r Y)).symm.trans
    (SignedInduction.take_eq _ _ T (vector_prefix v rfl T _ z))
  exact (ne (congrArg Sigma.fst eq)).elim

private theorem attach_value (r : Prefix.Path A k B) (Y : Tableau A) :
    ColumnInput.extend rfl v w (r.attach Y) = (vector v rfl Y (r.attach Y) : ℂ) * w Y := by
  rw [ColumnInput.extend,Fintype.sum_eq_single Y]
  intro T ne
  by_cases z : vector v rfl T (r.attach Y) = 0
  · simp [z]
  have eq := (SignedInduction.take_eq _ (Nat.le_add_right m k) Y (attach_extends r Y)).symm.trans
    (SignedInduction.take_eq _ _ T (vector_prefix v rfl T _ z))
  exact (ne (by simpa using eq.symm)).elim

theorem extend_prefix (p : GroupN m) :
    acts B (Prefix.embed p k) (ColumnInput.extend rfl v w) =
      ColumnInput.extend rfl v (acts A p w) := by
  funext Y
  obtain ⟨⟨D,r,T⟩,rfl⟩ := (basis m k B).surjective Y
  rw [basis_apply,acts,amplitude]
  by_cases ne : D = A
  · subst D
    rw [attach_value,acts,Finset.mul_sum]
    refine Finset.sum_congr rfl fun U _ => ?_
    rw [attach_value,attach_coeff r v U T]
    ring
  · rw [attach_zero _ _ _ _ ne]
    simp only [attach_zero v w r _ ne,mul_zero,Finset.sum_const_zero]

end

theorem extend_last (len : n = m+k) (v : Valid s A.val B.val)
    (w : Tableau A → ℂ) (p : GroupN k) :
    acts B ((band m n k len.ge).embed p) (ColumnInput.extend len v w) =
      (s.character p : ℂ) • ColumnInput.extend len v w := by
  funext Y
  simp only [acts,ColumnInput.extend,Pi.smul_apply,smul_eq_mul,Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun T _ => ?_
  have eq : (representation _).rep B ((band m n k len.ge).embed p) *ᵥ vector v len T =
      s.character p • vector v len T :=
    (band m n k len.ge).permute s _ B (v.separated _) _
  simp only [← mul_assoc,← Finset.sum_mul]
  have he := congrArg (fun a : ℝ => (a : ℂ) * w T) (congrFun eq Y)
  simpa only [Matrix.mulVec,dotProduct,Pi.smul_apply,smul_eq_mul,Complex.ofReal_mul,
    Complex.ofReal_sum] using he

private theorem earlier_band (le : d+h ≤ m) (p : GroupN h) (k : ℕ) :
    (band d (m+k) h (le.trans (Nat.le_add_right m k))).embed p =
      Prefix.embed ((band d m h le).embed p) k := by
  let L := band d m h le
  let U := band d (m+k) h (le.trans (Nat.le_add_right m k))
  apply Equiv.ext
  intro t
  by_cases hit : t ∈ Set.range U.slot
  · obtain ⟨j,rfl⟩ := hit
    have eq : U.embed p (U.slot j) = U.slot (p j) :=
      Perm.extendDomain_apply_image _ (Equiv.ofInjective U.slot U.inj) j
    rw [eq,show U.slot j = (L.slot j).castAdd k from rfl,Prefix.embed_cast]
    exact (congrArg (fun t : Fin m => t.castAdd k)
      (show L.embed p (L.slot j) = L.slot (p j) from
        Perm.extendDomain_apply_image _ (Equiv.ofInjective L.slot L.inj) j)).symm
  · have off : U.embed p t = t :=
      Perm.extendDomain_apply_not_subtype _ (Equiv.ofInjective U.slot U.inj) hit
    rw [off]
    by_cases late : m ≤ t.val
    · exact (Prefix.embed_suffix _ _ late).symm
    let i : Fin m := ⟨t.val,not_le.mp late⟩
    have ni : i ∉ Set.range L.slot := by
      rintro ⟨j,e⟩
      exact hit ⟨j,congrArg (fun t : Fin m => t.castAdd k) e⟩
    have off' : L.embed p i = i :=
      Perm.extendDomain_apply_not_subtype _ (Equiv.ofInjective L.slot L.inj) ni
    rw [show t = i.castAdd k from rfl,Prefix.embed_cast,off']


theorem extend_earlier (len : n = m+k) (v : Valid s A.val B.val) (w : Tableau A → ℂ)
    (p : GroupN h) (early : d+h ≤ m) (fit : d+h ≤ n) (r : ℂ)
    (act : acts A ((band d m h early).embed p) w = r • w) :
    acts B ((band d n h fit).embed p) (ColumnInput.extend len v w) =
      r • ColumnInput.extend len v w := by
  subst n
  rw [earlier_band early,extend_prefix,act]
  funext Y
  simp only [ColumnInput.extend,Pi.smul_apply,smul_eq_mul,Finset.mul_sum,mul_left_comm r]

variable {g : Geometry} {F : ℕ → YoungDiagram} {i j : ℕ}

theorem chain_action (z : Root)
    (ok : ∀ t < j, Valid (g.sign (row t)) (F t) (F (t+1))) (tip : B.val = F j)
    (hi : i < j) (len : (F (i+1)).card = (F i).card + h) (fit : (F i).card + h ≤ n)
    (p : GroupN h) :
    acts B ((band (F i).card n h fit).embed p) (g.chainAmp F j z) =
      ((g.sign (row i)).character p : ℂ) • g.chainAmp F j z := by
  induction j generalizing n with
  | zero => omega
  | succ j ih =>
    let K : Shape (F j).card := ⟨F j,rfl⟩
    have step : Valid (g.sign (row j)) K.val B.val := by rw [tip]; exact ok j (by omega)
    have le : (F j).card ≤ n := (size_le step.le).trans_eq B.property
    have sizes (u t : ℕ) (ut : u ≤ t) (tj : t ≤ j) : (F u).card ≤ (F t).card := by
      induction t,ut using Nat.le_induction with
      | base => exact le_rfl
      | succ t ut ih => exact (ih (by omega)).trans (size_le (ok t (by omega)).le)
    have ext {r : ℕ} (e : n = (F j).card + r) :
        (g.chainAmp F (j+1) z : Tableau B → ℂ) =
          ColumnInput.extend (K := K) e step (g.chainAmp F j z) :=
      funext fun Y => chain_extend (A := K) g F j z Y e step rfl tip
        (sizes 0 j (Nat.zero_le _) le_rfl)
    rcases (show i ≤ j from Nat.le_of_lt_succ hi).eq_or_lt with eq|lt
    · subst i
      have e : n = (F j).card + h := by rw [← len,← tip,B.property]
      rw [ext e]
      exact extend_last e step _ _
    · have early := len ▸ (sizes (i+1) j lt le_rfl)
      rw [ext (Nat.add_sub_of_le le).symm]
      exact extend_earlier _ step _ p early fit _
        (ih (B := K) (fun t ht => ok t (by omega)) rfl lt early)

end Fourier.Young.Cut.Panel
