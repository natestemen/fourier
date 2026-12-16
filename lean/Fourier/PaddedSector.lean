import Fourier.PaddedCapacity

/-!
# One circuit and one particle estimate for all degrees

The middle circuit has no degree parameter. Both signed transfers
also run on the entire public capacity. Only the basis codes of the
inputs and outputs depend on the number of occupied live modes.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.CliffordT.Antisym
open FiniteExterior Exterior Exterior.Seed Exterior.Padding Boolean.Arithmetic.Transfer Hybrid
variable (a : Plan) {q k : ℕ} (fit : wires a.height (bits a) ≤ q)
    {α β : Type} [LinearOrder α] [Fintype α] [LinearOrder β] [Fintype β]
    (ca : Fintype.card α ≤ a.K) (cb : Fintype.card β ≤ a.K)

def extent (hk : k ≤ a.K) : 2^a.height-k+k = 2^a.height :=
  Nat.sub_add_cancel (hk.trans a.covered)

def sector (hk : k ≤ a.K) (x : Space (Basis α k)) : State q :=
  input fit (labels a ca) ((Padding.packed α (extent a hk)).toEuclideanLin x)

theorem sector_norm (hk : k ≤ a.K) (x : Space (Basis α k)) :
    ‖sector a fit ca hk x‖ = ‖x‖ := by
  rw [sector,LinearIsometry.norm_map,norm_of_columns (packed_columns _)]

abbrev Bundle (a : Plan) (α : Type) :=
  Basis (Codeword (bits a)) (2^a.height) × (Fin (2^a.height) → Alphabet (2^a.height) α)

def particleBudget := (a.round.K:ℝ)*a.round.particleError + a.round.S*a.round.δ

def Acts (G : Circuit q) (U : Matrix β α ℂ) : Prop :=
  ∀ z : Space (Bundle a α), dist (eval G (tuples fit (labels a ca) z))
    (tuples fit (labels a cb) (along (extend (2^a.height) U) z)) ≤
      particleBudget a * ‖z‖

set_option maxHeartbeats 800000 in
theorem sector_error {G : Circuit q} {U : Matrix β α ℂ} (hU : Uᴴ * U = 1)
    (m : Acts a fit ca cb G U) (hk : k ≤ a.K) (x : Space (Basis α k)) :
    dist (eval (sandwich fit G) (sector a fit ca hk x))
      (sector a fit cb hk ((compound k U).toEuclideanLin x)) ≤ tol a.r * ‖x‖ := by
  have c := (compiled (h := a.height) (U := Padding.extend (2^a.height) U) a.round (show 2^a.height ≤ a.round.K from le_rfl) fit
    (labels a ca) (labels a cb) G (Padding.columns U hU) m
      ((Padding.packed α (extent a hk)).toEuclideanLin x)).1
  rw [norm_of_columns (packed_columns _),← apply_mul,lift_exact _ _ hU,apply_mul] at c
  exact c

theorem sector_gates (G : Circuit q) :
    (sandwich fit G).length ≤ 3200000*a.K*a.D^3 + G.length := by
  rw [length]
  exact Nat.add_le_add_right (preparation a).1 _

end Fourier.CliffordT.Antisym
