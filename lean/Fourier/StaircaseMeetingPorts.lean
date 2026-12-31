import Fourier.StaircaseMeetingSpectators
import Fourier.StaircaseSweepWiden

/-!
# Restricting a crossing to two edge records, one bit and one cache

A site implementation can be supplied on this smaller type. Its
correctness at one occupied sector is a statement only about classical
input and output strings. The surrounding cut, its spectator tag and
all the untouched addresses are handled by the placement proof.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT RectangleSchedule RectangleSchedule.Geometry Cauchy.Control Port Exterior.Batch
open Exchange.OpenRun

variable {b N p t r q m n k : ℕ} {a : FiniteExterior.Plan}

def mounted (m : ℕ) (f : Fin k ↪ Fin n) : Fin (m+k) ↪ Fin (m+n) :=
  join (front m n) (f.trans ⟨Fin.natAdd m,Fin.natAdd_injective _ _⟩)
    (fun i j => by simp [front,Fin.ext_iff];omega)

theorem project (f : Fin k ↪ Fin n) (x : Bits m) (y : Bits n) :
    Fin.append x y ∘ mounted m f = Fin.append x (y ∘ f) := by
  funext i
  cases i using Fin.addCases <;> simp [mounted,join,front]

theorem mount (f : Fin k ↪ Fin n) (U : Circuit (m+k)) {x y : Bits m} {c d : Bits n}
    (free : SameOutside f c d)
    (act : eval U (ket (Fin.append x (c ∘ f))) = ket (Fin.append y (d ∘ f))) :
    eval (place (mounted m f) U) (ket (Fin.append x c)) = ket (Fin.append y d) := by
  apply place_basis
  · intro j miss
    cases j using Fin.addCases with
    | left j => exact (miss ⟨j.castAdd _,by simp [mounted,join,front]⟩).elim
    | right j =>
      rw [Fin.append_right,Fin.append_right]
      apply free
      rintro ⟨i,rfl⟩
      exact miss ⟨Fin.natAdd m i,by simp [mounted,join]⟩
  · rw [project,project]
    exact act

structure Pair (m : ℕ) (R : Shelf a b r q) (w : Window (b := b) r q) where
  first : Circuit (m+w.width R)
  last : Circuit (m+w.width R)

namespace Pair
variable {R : Shelf a b r q} {w : Window (b := b) r q} (C : Pair m R w)

def old := place (mounted m (w.focus R)) C.first
def new := place (mounted m (w.focus R)) C.last
def cost := C.first.length + C.last.length

def run (U : Circuit m) : Circuit (m+R.width) :=
  C.old ++ place (front m R.width) U ++ reverse C.new

theorem price (U : Circuit m) : (C.run U).length = C.cost + U.length := by
  rw [run,List.length_append,List.length_append,reverse_length,old,new,place_length,place_length,
    place_length,cost,add_right_comm]
end Pair

variable (S : Site b) (R : Shelf (allocation N p t b) b S.rows S.cols)
    (space : S.todo.length < bitReserve b)
    (fit : HandOff.count (allocation N p t b) ≤ m) (T : Lists.Format N p t b)
    {P : Processor b N p t m} (B : Alphabet P)
    (C : Pair m R (window S space))

def low (z : S.Live) (i : (physicalTile z.val).Source) :=
  let x := input S z i
  Fin.append (resident fit (image T (x.shape (vertex S.rows S.cell))))
    (operand S R space (hit S z i) (Store.change x S.middle) (Store.change x (S.middle+1)))

def high (z : S.Live) (i : (physicalTile z.val).Target) :=
  let x := output S z i
  Fin.append (resident fit (image T (x.shape (vertex S.rows S.cell))))
    (operand S R space false (Store.change x (S.middle+1)) (Store.change x S.middle))

structure Local : Prop where
  before : ∀ (z : S.Live) (i : (physicalTile z.val).Source),
    eval C.first (ket (low S R space fit T z i)) =
      ket (Fin.append (B.first S z i) (fun _ => false))
  after : ∀ (z : S.Live) (i : (physicalTile z.val).Target),
    eval C.last (ket (high S R space fit T z i)) =
      ket (Fin.append (B.last S z i) (fun _ => false))

variable {S R space fit T B C}

theorem Local.enter (ok : Local S R space fit T B C) (z : S.Live) (i : (physicalTile z.val).Source) :
    eval C.old (ket (R.atVertex fit T (vertex S.rows S.cell) (input S z i))) =
      ket (Fin.append (B.first S z i) (tag S R z)) := by
  apply mount _ _ (outside_in S R space z i)
  rw [focus_in,quiet_tag]
  exact ok.before z i

theorem Local.leave (ok : Local S R space fit T B C) (z : S.Live) (i : (physicalTile z.val).Target) :
    eval C.new (ket (R.atVertex fit T (vertex S.rows S.cell) (output S z i))) =
      ket (Fin.append (B.last S z i) (tag S R z)) := by
  apply mount _ _ (outside_out S R space z i)
  rw [focus_out,quiet_tag]
  exact ok.after z i

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
