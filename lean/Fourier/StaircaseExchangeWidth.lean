import Fourier.StaircaseExchangeMeeting
import Fourier.StaircaseExchangeSigned
import Fourier.RibbonSize

/-!
# One public square capacity for both levels

Primary ribbons have two short operands. Secondary ribbons can have
much longer operands, but their outer shapes lie in the sparse
rounded diagram. Both cases fit the same physical plan.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Hardware
open Contents DiagramWindow.Ribbon Primary Secondary

def plan (N p r b m : ℕ) : FiniteExterior.Plan :=
  ⟨3*cutWidth b m+1,2+sizeBits N,localBits N p r + 2,Nat.succ_pos _⟩

variable {N n m b p r h k j l v z : ℕ} {K : Shape n} {B : Shape (n+k+h)}

theorem grid (cap : m ≤ 2*N) : 2*m < 2^(plan N p r b m).d := by
  rw [plan,sizeBits]
  dsimp only
  rw [pow_add,pow_add]
  have := Fourier.Layout.ceilLog_cover (N+1)
  omega

theorem primary_weight {P : Young.Cut.Panel.Plan l} (A : Shapes P v j)
    (t : Job) (i : Slot) (pos : 0 < z) : (t.operands A z).weight i ≤ z := by
  rw [Pair.weight]
  cases e : ((t.operands A z).entries i.side)[i.band]? with
  | none => exact Nat.zero_le _
  | some u =>
    have mem := List.mem_of_getElem? e
    simp only [Job.operands] at mem
    split at mem <;> exact word_short pos mem

def Ribbon.ofSource (R : DiagramWindow.Ribbon.Source .horizontal K B)
    (area : B.val.card ≤ m) (cap : m ≤ 2*N)
    (small : Fintype.card (Component K.val B.val) ≤ (plan N p r b m).K) :
    Ribbon (plan N p r b m) K B (h-(links K.val B.val).card) m :=
  ⟨(parameters R).1,(parameters R).2,area,grid cap,small,
    degree_le (parameters R).1 (parameters R).2 small R⟩

def Ribbon.ofTarget (T : Target .horizontal K B)
    (area : B.val.card ≤ m) (cap : m ≤ 2*N)
    (small : Fintype.card (Component K.val B.val) ≤ (plan N p r b m).K) :
    Ribbon (plan N p r b m) K B (h-(links K.val B.val).card) m :=
  ⟨(reverse_parameters T).1,(reverse_parameters T).2,area,grid cap,small,
    target_degree_le (reverse_parameters T).1 (reverse_parameters T).2 small T⟩

theorem primary_size {P : Young.Cut.Panel.Plan l} (A : Shapes P v j)
    (t : Job) (u : Move) (big : M ≤ b) (wide : b ≤ m)
    (sub : K.val ≤ B.val)
    (span : h+k ≤ (t.operands A (cutWidth b m)).weight u.x +
      (t.operands A (cutWidth b m)).weight u.y) :
    Fintype.card (Component K.val B.val) ≤ (plan N p r b m).K := by
  have pos := cut_positive big wide
  have hh := span.trans (Nat.add_le_add (primary_weight A t _ pos) (primary_weight A t _ pos))
  have size := (component_bound sub).trans (min_le_left _ _)
  rw [K.property,B.property] at size
  simp only [plan]
  omega

theorem secondary_size {D : YoungDiagram} {start : ℕ} (sparse : Sparse m b start D)
    (thin : Thin K.val B.val) (sub : B.val ≤ D) (late : start ≤ K.val.card) :
    Fintype.card (Component K.val B.val) ≤ (plan N p r b m).K := by
  have h := (sparse.ribbon thin sub late).1
  have hh : (Fintype.card (Component K.val B.val):ℝ) ≤ 3*(cutWidth b m:ℝ) :=
    h.trans (mul_le_mul_of_nonneg_left (Nat.le_ceil _) (by norm_num))
  exact (show Fintype.card (Component K.val B.val) ≤ 3*cutWidth b m by exact_mod_cast hh).trans
    (Nat.le_succ _)

end Fourier.Staircase.Exchange.Hardware
