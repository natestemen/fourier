import Fourier.CordicConstants

/-!
# Self-contained probability-angle evaluator

The old and new inputs can themselves be results of a previous program.
Derive constant zero and one from the enable reference. The only input
to the uniform coefficient generator is b. No external promise about
the bit strings or the arctangent constants is needed.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Cordic
open Compare

def tapeSize (k j b : ℕ) := probSize (k+2) j b (scaleBits b) (steps b)

theorem tape_size (k j b : ℕ) :
    tapeSize k j b = k + 2 + work j b (scaleBits b) (steps b) := prob_size _ _ _ _ _

theorem tape_bound (k j b : ℕ) : tapeSize k j b ≤ k + 2100*(j+b+1)^2 := by
  let d := j+b+1
  let g := scaleBits b
  have hs : g ≤ 2*b+8 := scale_le b
  have hj : j+g ≤ 8*d := by unfold d; omega
  have hr : steps b ≤ 3*d := by unfold steps d; omega
  have hl : length (j+g+4) (g+2) ≤ 223*d := by unfold length d; omega
  have ht := Nat.mul_le_mul hr hl
  have hx := Nat.pow_le_pow_left hj 2
  have hd : d ≤ d^2 := le_self_pow₀ (by unfold d; omega) (by decide)
  have hu : 2 + 30*j + 18*(j+g) + 16*(g+3) + 9*(b+1) ≤ 361*d := by unfold d; omega
  rw [tape_size]
  change k + 2 + work j b g (steps b) ≤ k + 2100*d^2
  unfold work
  nlinarith only [ht,hx,hd,hu,Nat.zero_le (d^2)]

variable {n k j : ℕ} (p : Program n k) (enable : Fin (n+k))
    (A B : Word (2*j) (n+k)) (b : ℕ)

/-- Even a repeated source operand is legal. -/
def seed : Program n (k+2) :=
  (p.snoc (.xor enable enable)).snoc (.neg (Fin.last (n+k)))

def zeroRef (m : ℕ) := (Fin.last m).castSucc
def oneRef (m : ℕ) := Fin.last (m+1)

theorem seed_keeps : Keeps p (seed p enable) :=
  (keeps_snoc _ _).trans (keeps_snoc _ _) (Nat.le_succ _)

theorem seed_zero (x : Bits n) : (seed p enable).values x (zeroRef (n+k)) = false := by
  rw [seed,zeroRef,Program.values_old,Program.values_new,Op.read]
  simp

theorem seed_one (x : Bits n) : (seed p enable).values x (oneRef (n+k)) = true := by
  erw [seed,oneRef,Program.values_new,Op.read,Program.values_new,Op.read]
  simp

def tape : Bundle n (tapeSize k j b) (b+1) :=
  let h := Nat.le_add_right k 2
  prob (seed p enable) (zeroRef (n+k)) (oneRef (n+k)) (lift h enable)
    (lift h ∘ A) (lift h ∘ B) b (extra b) (coefficient (scaleBits b)) (steps b)

theorem tape_keeps : Keeps p (tape p enable A B b).program :=
  (seed_keeps p enable).trans (prob_keeps _ _ _ _ _ _ _ _ _ _) (Nat.le_add_right _ _)

theorem tape_cost : (tape p enable A B b).program.cost =
    p.cost + 4 + price j b (scaleBits b) (steps b) := by
  let h := Nat.le_add_right k 2
  have e := prob_cost (seed p enable) (zeroRef (n+k)) (oneRef (n+k)) (lift h enable)
    (lift h ∘ A) (lift h ∘ B) b (extra b) (coefficient (scaleBits b)) (steps b)
  have eq : (seed p enable).cost = p.cost + 4 := by
    rw [seed,Program.cost,Program.cost]
    simp only [Op.cost]
  rw [eq] at e
  exact e

theorem tape_correct (x : Bits n) : (tape p enable A B b).number x =
    spec b (extra b) (coefficient (scaleBits b)) (steps b)
      (p.values x enable) (read p A x) (read p B x) := by
  let h := Nat.le_add_right k 2
  have keep := seed_keeps p enable
  have e := prob_correct (seed p enable) (zeroRef (n+k)) (oneRef (n+k)) (lift h enable)
    (lift h ∘ A) (lift h ∘ B) b (extra b) (coefficient (scaleBits b)) (steps b) x
    (seed_zero _ _ _) (seed_one _ _ _) (step_cap b) (coefficient_envelope _)
  rw [keep.use,keep.read,keep.read] at e
  exact e

noncomputable def physical (x : Bits n) := desired (p.values x enable) (read p A x) (read p B x)

theorem tape_accuracy (x : Bits n) :
    |((tape p enable A B b).number x:ℝ)*(Real.pi/2^(b+1)) - physical p enable A B x| ≤
      3/(2*2^b) := by
  rw [tape_correct]
  exact angle_error b _ _ _ _ (coefficient_accurate _)

/-- The alternative reversible angle-index oracle. -/
def indexOracle : Circuit (n+tapeSize k j b+(b+1)) := compiledOracle (tape p enable A B b)

theorem index_clean : CleanOracle (tape p enable A B b) (indexOracle p enable A B b) :=
  compiledOracle_clean _

theorem index_gates : (indexOracle p enable A B b).length =
    2*(p.cost + 4 + price j b (scaleBits b) (steps b)) + (b+1) := by
  let d := tape p enable A B b
  have e := d.program.oracle_gates le_rfl d.digits
  exact e.trans (congrArg (fun c => 2*c+(b+1)) (tape_cost p enable A B b))

end Fourier.CliffordT.Boolean.Arithmetic.Cordic
