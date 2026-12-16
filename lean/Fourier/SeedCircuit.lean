import Fourier.SeedWires

/-!
# A complete fixed-size antisymmetrization word

Each lane receives an independent w-bit seed. The transfer uses the
odd-even sorting schedule. The error bound is in the
full Hilbert norm and includes all scratch. It requires no test or
postselection on the seeds.
-/

noncomputable section
open scoped Classical
namespace Fourier.CliffordT.Antisym
open Boolean.Arithmetic.Transfer Exterior Exterior.Seed
variable {h w : ℕ} {α : Type} [LinearOrder α] (e : α ↪o Codeword w)

def start (h : ℕ) : Basis α (2^h) ↪ Bits (wires h w) where
  toFun P := source e h ((fun _ => 0),P)
  inj' _ _ eq := (Prod.mk.inj ((source e h).injective eq)).2

def prepare (h w : ℕ) := Hadamard.spread (random h w) ++ circuit h w

theorem price (h w : ℕ) : (prepare h w).length ≤
    2^h*w + (90*(2^h*h^2*(17*w+1)) + 2*width h w + 1) := by
  rw [prepare,List.length_append,Hadamard.length]
  exact Nat.add_le_add_left (gates h w) _

theorem size (h w : ℕ) : wires h w ≤ 2*width h w + 2^h*h^2*(17*w+1) := by
  have := workspace h w
  unfold wires
  omega

variable [Fintype α]

theorem randomized (x : Space (Basis α (2^h))) :
    eval (Hadamard.spread (random h w)) (Code.encode (start e h) x) =
      Code.encode (source e h) (uniform (2^h) (2^w) x) :=
  Hadamard.load _ _ _ (fun P j => blank (e ∘ Exterior.word P) j)
    (fun a P => outside (fun _ => 0) a (e ∘ Exterior.word P))
    (fun P z => onto (fun _ => 0) (e ∘ Exterior.word P) z) x

theorem error {p : ℕ} (fit : 2*h + 2*p ≤ w) (x : Space (Basis α (2^h))) :
    dist (eval (prepare h w) (Code.encode (start e h) x))
      (Code.encode (image e h) (prepared (2^w) x)) ≤ ((2:ℝ)^p)⁻¹ * ‖x‖ := by
  rw [prepare,eval_append,randomized]
  exact transfer_error e fit x

theorem reverse_error {p : ℕ} (fit : 2*h + 2*p ≤ w) (x : Space (Basis α (2^h))) :
    dist (eval (reverse (prepare h w)) (Code.encode (image e h) (prepared (2^w) x)))
      (Code.encode (start e h) x) ≤ ((2:ℝ)^p)⁻¹ * ‖x‖ := by
  rw [eval_reverse, ← (eval (prepare h w)).isometry.dist_eq,
    LinearIsometryEquiv.apply_symm_apply,dist_comm]
  exact error e fit x

end Fourier.CliffordT.Antisym
