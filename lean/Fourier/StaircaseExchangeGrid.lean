import Fourier.StaircaseExchangeFitted

/-!
# Physical images of a coherent family of real open rectangles

Each label chooses a different real pair. The source and target words
share a single public array. The only local correctness checks are on
the two encoding changes in each slot.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open RectangleSchedule.Geometry CliffordT

variable {ι : Type} [Fintype ι] {c q m N t p r k n h : ℕ}
    {G : Processor m N p r n}
    {w : Array.Slot → Circuit (n+t)}

def paths (D : ι → Panel m c q) :
    Lines m (fun i => (D i).beginAt) (Array.order c q) (fun i => (D i).finish) :=
  fun i => (D i).trail

structure Grid (ι : Type) [Fintype ι] (c q : ℕ) (G : Processor m N p r n) (t k : ℕ)
    (w : Array.Slot → Circuit (n+t)) where
  panel : ι → Panel m c q
  left : Layout (fun i => (panel i).beginAt) (n+t)
  right : Layout (fun i => (panel i).finish) (n+t)
  adapters : Chain (fitted ι G t k) w (paths panel) left right

namespace Grid
variable (D : Grid ι c q G t k w)

abbrev Input := Family (fun i => (D.panel i).beginAt)
abbrev Output := Family (fun i => (D.panel i).finish)

def transform (x : D.Input) : D.Output := fun i => rectangle (D.panel i).signs (x i)
def inverse (y : D.Output) : D.Input := fun i => (rectangle (D.panel i).signs).symm (y i)

theorem action (x : D.Input) : (paths D.panel).run x = D.transform x :=
  funext fun i => (D.panel i).action _

theorem error (x : D.Input) :
    dist (eval (Array.emit w (Array.order c q)) (code D.left x)) (code D.right (D.transform x)) ≤
      ((2*(c*q) : ℕ) : ℝ)*tol (localBits N p r)*‖code D.left x‖ := by
  rw [← D.action,← Nat.mul_assoc,← Array.order_length]
  exact chain_error D.adapters x

theorem backward (y : D.Output) :
    dist (eval (reverse (Array.emit w (Array.order c q))) (code D.right y))
        (code D.left (D.inverse y)) ≤
      ((2*(c*q) : ℕ) : ℝ)*tol (localBits N p r)*‖code D.right y‖ := by
  have e : D.transform (D.inverse y) = y := funext fun i => rectangle_surjective _ _
  have unit := (paths D.panel).preserve D.left D.right (D.inverse y)
  rw [D.action,e] at unit
  rw [Hardware.turn,dist_comm,unit]
  simpa only [e] using D.error (D.inverse y)

include D in
theorem cost_each :
    ∀ s ∈ Array.order c q, (w s).length ≤ G.word.length+k :=
  chain_price D.adapters

variable {A B : Point N (n+t)} {P : Machine.Program}
    {req : Requests N (n+t)}

def Images (A B : Point N (n+t)) : Prop :=
  ∀ ψ, ∃ x : D.Input, A.view ψ = code D.left x ∧ B.view ψ = code D.right (D.transform x)

def forwardSlot (image : D.Images A B) : CliffordT.Slot A.view B.view where
  word := Array.emit w (Array.order c q)
  error := ((2*(c*q) : ℕ) : ℝ)*tol (localBits N p r)
  nonneg := mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _)
  clean ψ := by
    obtain ⟨x,left,right⟩ := image ψ
    have e := D.error x
    rw [← left,← right,A.view.norm_map] at e
    exact e

def reverseSlot (image : D.Images A B) : CliffordT.Slot B.view A.view where
  word := reverse (Array.emit w (Array.order c q))
  error := ((2*(c*q) : ℕ) : ℝ)*tol (localBits N p r)
  nonneg := mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _)
  clean ψ := by
    rw [Hardware.turn,dist_comm]
    exact (D.forwardSlot image).clean ψ

theorem emit_piece (image : D.Images A B)
    (run : Machine.Run P A.pc B.pc ((Array.emit w (Array.order c q)).map Machine.token) h) :
    Budget.Fragment P req p r A B [] (Array.emit w (Array.order c q)) (2*(c*q)) h 0 :=
  .localOp (D.forwardSlot image) run le_rfl

theorem read_piece (image : D.Images A B)
    (run : Machine.Run P B.pc A.pc
      ((reverse (Array.emit w (Array.order c q))).map Machine.token) h) :
    Budget.Fragment P req p r B A [] (reverse (Array.emit w (Array.order c q))) (2*(c*q)) h 0 :=
  .localOp (D.reverseSlot image) run le_rfl

end Grid
end Fourier.Staircase.Exchange.OpenRun
