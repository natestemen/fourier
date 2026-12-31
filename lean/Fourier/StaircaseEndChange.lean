import Fourier.StaircaseEndRepack

/-!
# In-place conversion using two independently sized workspaces

The query calculation fits in the first frame, and compression fits in
the second frame. The larger frame determines the total space. Neither
frame is retained by the profile processor.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Stream
open RectangleSchedule RectangleSchedule.Geometry
open Sweep Sweep.Mobile.MeetingEdge CliffordT CliffordT.Boolean Cauchy.Cuts.Runs Wire

variable {b m r q k N p t Q : ℕ} {g H : Geometry} {f : Frontier} {cs : List Cell}
    {R : Shelf (allocation N p t b) b r q} (fit : Port.HandOff.count (allocation N p t b) ≤ m)
    (av : Ready r q f cs) (room : Store.count H f ≤ 2*b)
    (P : Query (allocation N p t b) b k)

structure Encoder (R : Shelf (allocation N p t b) b r q) (m k Q : ℕ) where
  compress : Job (storeSize b) (m+R.width)
  querySpace : extent R m k ≤ Q
  compressSpace : m+R.width+compress.size+storeSize b ≤ Q

namespace Encoder
variable (D : Encoder R m k Q) (F : Field (m+R.width) Q) (G : Field (storeSize b) Q)

def source := (((Field.identity (m+R.width)).post (blank (one (allocation N p t b)))).post
  (blank k)).post (blank (storeSize b))
def joined := twin (((Field.identity (m+R.width)).post (blank (one (allocation N p t b)))).post
  (blank k)) (storeSize b)

def word : Circuit Q :=
  F.word ((source (R := R)).expand D.querySpace) ++
    lift D.querySpace (expand R fit av room P) ++
    ((joined (R := R)).expand D.querySpace).word
      ((inject D.compress.size (storeSize b)).expand D.compressSpace) ++
    lift D.compressSpace (erase D.compress) ++
    ((insert (m+R.width) (storeSize b) D.compress.size).expand D.compressSpace).word G

def price (s : ℕ) := total N p t b r q s k + 30*D.compress.size + 7*(m+R.width+storeSize b)

theorem word_cost : (D.word fit av room P F G).length ≤ F.cost + D.price (Store.count H f) + G.cost := by
  simp only [word,List.length_append,lift_length]
  apply (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add
    (Field.length _ _) (expand_cost _ _ _ _ _)) (Field.length _ _))
    (erase_cost _)) (Field.length _ _)).trans
  simp only [source,joined,inject,insert,Field.expand_cost,twin_cost,Field.cost_post,
    Field.cost_pre,Field.cost_id,ones_blank,price]
  omega

variable (T : Port.Lists.Format N p t b) (small : b ≤ 2*N) (norm : Port.Lists.Canonical T)
    (good : R.Fits g) (x : g.Cut f cs)

include small norm good in
theorem word_at (compressed : D.compress.program.answer D.compress.output (Reserve.code H b x) =
    R.atVertex fit T 0 x) :
    eval (D.word fit av room P F G) (ket (F.code (R.atVertex fit T 0 x))) =
      ket (G.code (Reserve.code H b x)) := by
  let u := R.atVertex fit T 0 x
  let v := Reserve.code H b x
  have step : eval (expand R fit av room P) (ket ((source (R := R) (k := k)).code u)) =
      ket ((joined (R := R) (k := k)).code (Fin.append u v)) := by
    rw [joined,twin_code]
    exact expand_at R fit av room P T small norm good x
  have e := erase_at D.compress u v compressed
  rw [word,eval_append,eval_append,eval_append,eval_append,Field.acts,
    lift_at _ D.querySpace _ _ _ _ step,Field.acts,
    lift_at _ D.compressSpace _ _ _ _ e,Field.acts]

end Encoder
end Fourier.Staircase.Profile.EdgeScan.Stream
