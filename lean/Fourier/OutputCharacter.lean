import Fourier.PlacementAction
import Fourier.SignedLift
import Fourier.InputSum

/-!
# The full output has the required character

For a stream of old letters with at most one star, sum the normalized
group columns over every input tableau and star placement. The last
positions transform with the character of the old strip. An exchange
of two old letters acts on its signed input vector. An exchange at the
star acts on the placement weights.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.InputStrip.Placement
open Contents Strip Young Young.StripSeed Young.SignedInduction Equiv

variable {m n k h M : ℕ}

def act : {h : ℕ} → Fin h → Fin h → Placement k h → Placement k h
  | _, _, _, .plain => .plain
  | _, i, j, .star t => .star (swap i j t)

theorem act_twice (i j : Fin h) (p : Placement k h) : act i j (act i j p) = p := by
  cases p <;> simp [act]

def interchange (k : ℕ) (i j : Fin h) : Perm (Placement k h) :=
  ⟨act i j,act i j,act_twice i j,act_twice i j⟩

private theorem adjacent_slots (p : Placement k h) (a b : Fin k)
    (e : (p.slot a).val+1 = (p.slot b).val) : a.val+1 = b.val := by
  have ab := p.slot_mono.lt_iff_lt.mp (show p.slot a < p.slot b by omega)
  by_contra ne
  let c : Fin k := ⟨a.val+1,by omega⟩
  have ac := p.slot_mono (show a < c from Nat.lt_succ_self _)
  have cb := p.slot_mono (show c < b from (show a.val+1 < b.val by omega))
  omega

private theorem weight_adj (d : Orientation) (i j : Fin (k+1)) (adj : i.val+1 = j.val) :
    (star i).weight d = d.phase * (star j).weight d := by
  rw [weight,weight,show k - i.val = k - j.val + 1 by omega,pow_succ]
  ring

private theorem weight_back (d : Orientation) (i j : Fin (k+1)) (adj : i.val+1 = j.val) :
    (star j).weight d = d.phase * (star i).weight d := by
  rw [weight_adj d i j adj,← mul_assoc]
  cases d <;> simp [Orientation.phase]

variable (start : m ≤ n) (len : M = m+k) (g : GroupN n)
  (s d : Orientation) {A : Shape M} (B : Shape (n+h)) (X : Tableau A → ℝ)
  (eig : SignedSuffix d m X) (p : Placement k h)

def term : Tableau B → ℝ := p.weight d • lift s B X (run start len g p)

include eig in
theorem old_pair (a b : Fin k) (adj : (p.slot a).val+1 = (p.slot b).val) :
    (representation (n+h)).rep B
        (swap (Fin.natAdd n (p.slot a)) (Fin.natAdd n (p.slot b))) *ᵥ
        term start len g s d B X p =
      d.phase • term start len g s d B X p := by
  let u : Fin M := ⟨m+a.val,by omega⟩
  let v : Fin M := ⟨m+b.val,by omega⟩
  have uv : u.val + 1 = v.val := by
    have := adjacent_slots p a b adj
    dsimp [u,v]
    omega
  have bd := fits start len p
  have rule := lift_image s B X (run start len g p) bd u v uv d.phase
    (eig u v uv (Nat.le_add_right _ _))
  rw [old_image start len g p a _ rfl,old_image start len g p b _ rfl] at rule
  rw [term,Matrix.mulVec_smul,rule,smul_comm]

include eig in
theorem term_action (i j : Fin h) (adj : i.val+1 = j.val) :
    (representation (n+h)).rep B (swap (Fin.natAdd n i) (Fin.natAdd n j)) *ᵥ
        term start len g s d B X p =
      d.phase • term start len g s d B X (act i j p) := by
  cases p with
  | plain => exact old_pair start len g s d B X eig plain i j adj
  | star t =>
    by_cases ti : t = i
    · subst t
      rw [act,swap_apply_left,term,term,Matrix.mulVec_smul,lift_action,
        move_star start len g i j adj,smul_smul,weight_adj d i j adj]
    by_cases tj : t = j
    · subst t
      have back : swap (Fin.natAdd n i) (Fin.natAdd n j) * run start len g (star j) =
          run start len g (star i) := by
        rw [← move_star start len g i j adj,← mul_assoc,swap_mul_self,one_mul]
      rw [act,swap_apply_right,term,term,Matrix.mulVec_smul,lift_action,
        back,smul_smul,weight_back d i j adj]
    rw [act,swap_apply_of_ne_of_ne ti tj]
    obtain ⟨a,rfl⟩ := Fin.exists_succAbove_eq (Ne.symm ti)
    obtain ⟨b,rfl⟩ := Fin.exists_succAbove_eq (Ne.symm tj)
    exact old_pair start len g s d B X eig (star t) a b adj

def collect : Tableau B → ℝ :=
  ∑ p : Placement k h, term start len g s d B X p

include eig in
theorem collect_signed : SignedSuffix d n (collect start len g s d B X) := by
  intro a b adj lo
  let i : Fin h := ⟨a.val-n,by omega⟩
  let j : Fin h := ⟨b.val-n,by omega⟩
  have ij : i.val+1 = j.val := by dsimp [i,j]; omega
  have ea : a = Fin.natAdd n i := Fin.ext (Nat.add_sub_of_le lo).symm
  have eb : b = Fin.natAdd n j := Fin.ext (Nat.add_sub_of_le (by omega : n ≤ b.val)).symm
  rw [← representation_swap B a b adj,ea,eb,collect,Matrix.mulVec_sum,Finset.smul_sum]
  refine Eq.trans ?_ (Equiv.sum_comp (interchange k i j) (fun p =>
    d.phase • term start len g s d B X p))
  exact Finset.sum_congr rfl fun p _ => term_action start len g s d B X eig p i j ij

end Fourier.DiagramWindow.InputStrip.Placement
