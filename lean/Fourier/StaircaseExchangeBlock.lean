import Fourier.StaircaseExchangeWires

/-!
# Tagged physical cell with entry and erasure words

A common tag distinguishes orthogonal spectator sectors even when
their interlacing records coincide. The middle operation is placed
on the same wires in every sector. Approximate changes of basis are
allowed, with separate estimates at the two actual endpoints.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Hardware
open CliffordT Staircase.Cauchy

variable {n t N : ℕ} {ι : Type} [Fintype ι]

def pack (tag : ι ↪ Bits t) (x : ι → State n) :=
  ∑ i, Control.embed (tag i) n (x i)

def framed (t : ℕ) (G : Circuit n) (before after : Circuit (n+t)) :=
  before ++ place (Control.front n t) G ++ reverse after

theorem cost (G : Circuit n) (before after : Circuit (n+t)) :
    (framed t G before after).length = before.length+G.length+after.length := by
  rw [framed,List.length_append,List.length_append,reverse_length,place_length]

theorem turn {m : ℕ} (g : Circuit m) (x y : State m) :
    dist (eval (reverse g) y) x = dist y (eval g x) := by
  rw [eval_reverse,← (eval g).isometry.dist_eq ((eval g).symm y) x,
    LinearIsometryEquiv.apply_symm_apply]

variable {G : Circuit n} {before after : Circuit (n+t)} {δ ε : ℝ}

theorem control (tag : ι ↪ Bits t) (x y : ι → State n)
    (pos : 0 ≤ δ) (step : ∀ i, dist (eval G (x i)) (y i) ≤ δ*‖x i‖) :
    dist (eval (place (Control.front n t) G) (pack tag x)) (pack tag y) ≤ δ*‖pack tag x‖ :=
  Control.combine tag _ (fun _ => G) x y (fun _ => Control.place_run _ _) pos step

theorem frame_error (tag : ι ↪ Bits t) (x y : ι → State n)
    (pos : 0 ≤ δ) (step : ∀ i, dist (eval G (x i)) (y i) ≤ δ*‖x i‖)
    {u v : State (n+t)} (unit : ‖pack tag x‖ = ‖u‖)
    (first : dist (eval before u) (pack tag x) ≤ ε*‖u‖)
    (last : dist (eval after v) (pack tag y) ≤ ε*‖u‖) :
    dist (eval (framed t G before after) u) v ≤ (ε+δ+ε)*‖u‖ := by
  have e := control tag x y pos step
  rw [unit] at e
  rw [framed,eval_append,turn,eval_append,add_mul,add_mul]
  apply (dist_triangle _ (pack tag y) _).trans
  rw [dist_comm (pack tag y)]
  refine add_le_add ((dist_triangle _ _ _).trans (add_le_add ?_ e)) last
  rw [(eval _).isometry.dist_eq]
  exact first

/-- The entry and exit conditions describe only the prepared and
unprepared labels. The action of the middle word is proved separately. -/
structure Images (A B : Point N (n+t)) (before after : Circuit (n+t))
    (tag : ι ↪ Bits t) (op : State n → State n → Prop) (ε : ℝ) where
  input : Logical N → ι → State n
  output : Logical N → ι → State n
  action : ∀ ψ i, op (input ψ i) (output ψ i)
  unit : ∀ ψ, ‖pack tag (input ψ)‖ = ‖ψ‖
  enter : ∀ ψ, dist (eval before (A.view ψ)) (pack tag (input ψ)) ≤ ε*‖ψ‖
  leave : ∀ ψ, dist (eval after (B.view ψ)) (pack tag (output ψ)) ≤ ε*‖ψ‖

namespace Images
variable {A B : Point N (n+t)} {tag : ι ↪ Bits t} {op : State n → State n → Prop}
    (image : Images A B before after tag op ε) (pos : 0 ≤ δ) (hp : 0 ≤ ε)
    (step : ∀ {x y}, op x y → dist (eval G x) y ≤ δ*‖x‖)

def slot : CliffordT.Slot A.view B.view where
  word := framed t G before after
  error := ε+δ+ε
  nonneg := by positivity
  clean ψ := by
    rw [← A.view.norm_map ψ]
    refine frame_error tag (image.input ψ) (image.output ψ) pos (fun i => step (image.action ψ i))
      ?_ ?_ ?_ <;> rw [A.view.norm_map]
    · exact image.unit ψ
    · exact image.enter ψ
    · exact image.leave ψ

include image pos hp step in
theorem piece {P : Machine.Program} {req : Requests N (n+t)} {p r k : ℕ}
    (bound : ε+δ+ε ≤ tol (localBits N p r))
    (run : Machine.Run P A.pc B.pc ((framed t G before after).map Machine.token) k) :
    Budget.Fragment P req p r A B [] (framed t G before after) 1 k 0 :=
  .localOp (image.slot pos hp step) run (by simpa only [Nat.cast_one,one_mul] using bound)

end Images
end Fourier.Staircase.Exchange.Hardware
