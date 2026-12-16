import Fourier.OpenMargins

/-!
# Weighted register bijections for the two independent shuffles

Each step inserts a final name at one signed star position or leaves
the permutation unchanged. This is an exact bijection on the product
of registers including the old names. The normalization and sign are
checked before composing any number of rows and columns.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Shuffle
open Young Contents Strip DiagramWindow InputStrip
variable {n k h : ℕ}

structure State where
  Label : Type
  amp : Label → ℂ

def unit : State := ⟨Unit,fun _ => 1⟩
def product (u v : State) : State := ⟨u.Label × v.Label,fun z => u.amp z.1 * v.amp z.2⟩

scoped infixr:67 " ⊗ₛ " => product

structure Wiring (u v : State) where
  run : u.Label ≃ v.Label
  correct : ∀ x, v.amp (run x) = u.amp x

scoped infix:25 " ≃ₛ " => Wiring

namespace Wiring
variable {u v w z : State}

def refl (u : State) : u ≃ₛ u := ⟨Equiv.refl _,fun _ => rfl⟩

def cast (h : u = v) : u ≃ₛ v := by subst v; exact refl _

def symm (e : u ≃ₛ v) : v ≃ₛ u :=
  ⟨e.run.symm,fun x => by rw [← e.correct,e.run.apply_symm_apply]⟩

def trans (e : u ≃ₛ v) (f : v ≃ₛ w) : u ≃ₛ w :=
  ⟨e.run.trans f.run,fun x => by rw [Equiv.trans_apply,f.correct,e.correct]⟩

def pair (e : u ≃ₛ v) (f : w ≃ₛ z) : u ⊗ₛ w ≃ₛ v ⊗ₛ z :=
  ⟨Equiv.prodCongr e.run f.run,fun a => congrArg₂ (· * ·) (e.correct a.1) (f.correct a.2)⟩

def swap (u v : State) : u ⊗ₛ v ≃ₛ v ⊗ₛ u :=
  ⟨Equiv.prodComm _ _,fun a => mul_comm (v.amp a.2) (u.amp a.1)⟩

def assoc (u v w : State) : (u ⊗ₛ v) ⊗ₛ w ≃ₛ u ⊗ₛ v ⊗ₛ w :=
  ⟨Equiv.prodAssoc _ _ _,fun a => (mul_assoc (u.amp a.1.1) (v.amp a.1.2) (w.amp a.2)).symm⟩

def interchange (u v w z : State) : (u ⊗ₛ v) ⊗ₛ (w ⊗ₛ z) ≃ₛ (u ⊗ₛ w) ⊗ₛ (v ⊗ₛ z) :=
  ⟨⟨fun a => ((a.1.1,a.2.1),(a.1.2,a.2.2)),fun a => ((a.1.1,a.2.1),(a.1.2,a.2.2)),
    fun _ => rfl,fun _ => rfl⟩,fun _ => mul_mul_mul_comm _ _ _ _⟩

def trivial (u : State) [Unique u.Label] (h : ∀ a, u.amp a = 1) : u ≃ₛ unit :=
  ⟨Equiv.ofUnique u.Label Unit,fun a => (h a).symm⟩

def one (u : State) : unit ⊗ₛ u ≃ₛ u := ⟨Equiv.punitProd _,fun a => (one_mul (u.amp a.2)).symm⟩

end Wiring

def perm (d : Orientation) (n : ℕ) : State :=
  ⟨GroupN n,fun p => (d.character p : ℂ) / Law.root n⟩

def star (d : Orientation) (k h : ℕ) : State :=
  ⟨Placement k h,fun t => (t.weight d : ℂ)⟩

theorem star_step (d : Orientation) (u : Placement k h) (p : GroupN k) :
    (d.character (u.perm p) : ℂ) / Law.root h =
      (u.weight d : ℂ) * ((d.character p : ℂ) / Law.root k) := by
  cases u with
  | plain => simp [Placement.weight,Placement.perm]
  | star t =>
    have ch : d.character (StarShuffle.shuffle t p) = d.phase^(k-t.val) * d.character p := by
      cases d with
      | horizontal => simp [Orientation.character,Orientation.phase]
      | vertical =>
        simp only [Orientation.character,Orientation.phase,StarShuffle.shuffle_sign]
        change (((-1 : ℤ) ^ _ * (Equiv.Perm.sign p : ℤ) : ℤ) : ℝ) = _
        simp
    have sq : Law.root (k+1) = (Real.sqrt ((k:ℝ)+1) : ℂ) * Law.root k := by
      simp only [Law.root,Nat.factorial_succ,Nat.cast_mul,Nat.cast_add,Nat.cast_one,
        Real.sqrt_mul (by positivity : 0 ≤ (k:ℝ)+1),Complex.ofReal_mul]
    rw [Placement.perm,ch,sq,Placement.weight,Complex.ofReal_div,Complex.ofReal_mul,div_mul_div_comm]

def insert (d : Orientation) (hit : h = k ∨ h = k+1) : star d k h ⊗ₛ perm d k ≃ₛ perm d h := by
  let f := fun z : Placement k h × GroupN k => z.1.perm z.2
  have surj : Function.Surjective f := by
    intro p
    obtain ⟨a,b,e⟩ := Placement.surjective hit p
    exact ⟨(a,b),e⟩
  exact ⟨Equiv.ofBijective f ⟨Placement.injective,surj⟩,fun u => star_step d u.1 u.2⟩

def family (F : ℕ → State) (n : ℕ) : State :=
  ⟨∀ i : Fin n, (F i.val).Label,fun z => ∏ i : Fin n, (F i.val).amp (z i)⟩

def nil (F : ℕ → State) : family F 0 ≃ₛ unit := by
  letI : Unique (family F 0).Label := inferInstanceAs (Unique (∀ i : Fin 0, (F i.val).Label))
  exact Wiring.trivial _ (fun x => by simp [family])

def snoc (F : ℕ → State) (n : ℕ) : family F (n+1) ≃ₛ family F n ⊗ₛ F n := by
  let E := Fin.snocEquiv (fun i : Fin (n+1) => (F i.val).Label)
  refine ⟨E.symm.trans (Equiv.prodComm _ _),fun z => ?_⟩
  exact (Fin.prod_univ_castSucc (fun i : Fin (n+1) => (F i.val).amp (z i))).symm

def cons (F : ℕ → State) (n : ℕ) : family F (n+1) ≃ₛ F 0 ⊗ₛ family (fun j => F (j+1)) n := by
  let E := Fin.consEquiv (fun i : Fin (n+1) => (F i.val).Label)
  exact ⟨E.symm,fun z =>
    (Fin.prod_univ_succ (fun i : Fin (n+1) => (F i.val).amp (z i))).symm⟩

def agree {F G : ℕ → State} (e : ∀ i < n, F i = G i) : family F n ≃ₛ family G n := by
  induction n with
  | zero => exact (nil F).trans (nil G).symm
  | succ n ih =>
    exact (snoc F n).trans (((ih (fun i h => e i (by omega))).pair
      (Wiring.cast (e _ (by omega)))).trans (snoc G n).symm)

def support {α : Type} (v : α → ℂ) : State := ⟨Occupied v,fun a => v a.val⟩

def supportPair {A B C : Type} (e : A × B ≃ C) (u : A → ℂ) (v : B → ℂ) (w : C → ℂ)
    (eq : ∀ a b, w (e (a,b)) = u a * v b) : support w ≃ₛ support u ⊗ₛ support v := by
  let f : Occupied u × Occupied v → Occupied w := fun z =>
    ⟨e (z.1.val,z.2.val),by rw [eq];exact mul_ne_zero z.1.property z.2.property⟩
  have bij : Function.Bijective f := by
    constructor
    · intro a b h
      have he := Prod.mk.inj (e.injective (congrArg Subtype.val h))
      exact Prod.ext (Subtype.ext he.1) (Subtype.ext he.2)
    · rintro ⟨z,hz⟩
      obtain ⟨⟨a,b⟩,rfl⟩ := e.surjective z
      rw [eq] at hz
      exact ⟨(⟨a,left_ne_zero_of_mul hz⟩,⟨b,right_ne_zero_of_mul hz⟩),rfl⟩
  exact Wiring.symm ⟨Equiv.ofBijective f bij,fun z => eq z.1.val z.2.val⟩

def samples {A : Type} {v : A → ℂ} (u : Sampler v) :
    support v ≃ₛ ⟨u.Seed,fun z => (u.weight z : ℂ)⟩ :=
  Wiring.symm ⟨u.supportEquiv,u.at_seed⟩

end Fourier.RectangleSchedule.Geometry.Shuffle
