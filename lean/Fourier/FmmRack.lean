import Fourier.FmmGapTape

/-!
# Both root lookups and the signed transduction port

The two dictionaries and all request registers are references to one
input tape. The two complete rectangle gathers are shared by the batch.
Only the final absolute difference and sign are specific to a site.
-/

namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior Rect.Bank

structure Rack (a : Plan) (n k h g : ℕ) where
  rows : Rect.Bank n k h a.d a.R
  cols : Rect.Bank n k h a.d a.R
  same : rows.tape = cols.tape
  addr : Fin (2^h) → Word g (n+k)
  active : Fin (2^h) → Fin (n+k)

namespace Rack
variable {a : Plan} {n k h g : ℕ} (D : Rack a n k h g)

def top := D.rows.lane true D.addr (a.d+1)

def second := D.cols.inheritTape (oneCash_ge g h a.d a.R k) D.top.tape

def roots := D.second.lane false (afterAddr D.addr a.d a.R) (a.d+1)

theorem first_keeps : Keeps D.rows.tape D.top.tape := D.rows.lane_keeps true D.addr _
theorem cols_kept : Keeps D.cols.tape D.top.tape := by rw [←D.same]; exact D.first_keeps
theorem second_keeps : Keeps D.top.tape D.roots.tape := D.second.lane_keeps _ _ _
theorem keeps : Keeps D.rows.tape D.roots.tape :=
  D.first_keeps.trans D.second_keeps (oneCash_ge _ _ _ _ _)

abbrev limit (a : Plan) (g h k : ℕ) := twoCash g h a.d a.R k
def stop (a : Plan) (g h k : ℕ) := GapTape.endAt (limit a g h k) a.d

theorem stop_eq (a : Plan) (g h k : ℕ) : stop a g h k =
    k + 2 * Rect.Bank.bill g h a.d a.R + 16*a.d + 4 := by
  unfold stop limit GapTape.endAt GapTape.diffEnd twoCash oneCash
  omega

variable (u : Fin (2^h))

def row : Word a.R (n+limit a g h k) :=
  fun j => lift (oneCash_ge g h a.d a.R _) (D.top.output (u,j))

def col : Word a.R (n+limit a g h k) := fun j => D.roots.output (u,j)

def tap (a : Plan) (g h : ℕ) : Fin (n+k) → Fin (n+limit a g h k) :=
  lift (twoCash_ge _ _ _ _ _)

def dist := GapTape.finish D.roots.tape (tap a g h D.rows.z) (tap a g h D.rows.one)
    (tap a g h (D.active u)) (tap a g h ∘ D.cols.request u) (tap a g h ∘ D.rows.request u)

def port : Port a n (stop a g h k) :=
  let e := GapTape.ge (limit a g h k) a.d
  ⟨(D.dist u).program,lift e (tap a g h (D.active u)),(D.dist u).flag,
    lift e ∘ D.row u,lift e ∘ D.col u,(D.dist u).digits⟩

theorem dist_keeps : Keeps D.roots.tape (D.dist u).program :=
  GapTape.finish_keeps _ _ _ _ _ _

theorem enabled (x : Bits n) :
    (D.port u).table.values x (D.port u).active = D.rows.tape.values x (D.active u) :=
  ((D.dist_keeps u).use (GapTape.ge _ _) x _).trans (D.keeps.use (twoCash_ge _ _ _ _ _) x _)

theorem row_read (x : Bits n) :
    read (D.port u).table (D.port u).row x =
      value (fun j => (D.rows.run true (a.d+1) D.addr).bits x (u.val,j)) := by
  refine ((D.dist_keeps u).read (GapTape.ge _ _) x (D.row u)).trans ?_
  refine Eq.trans ?_ (D.rows.lane_correct true D.addr (a.d+1) x u)
  exact congrArg value (funext fun j => D.second_keeps.use (oneCash_ge _ _ _ _ _) x _)

theorem col_read (x : Bits n) :
    read (D.port u).table (D.port u).col x =
      value (fun j => (D.second.run false (a.d+1) (afterAddr D.addr a.d a.R)).bits x (u.val,j)) :=
  ((D.dist_keeps u).read (GapTape.ge _ _) x (D.col u)).trans
    (D.second.lane_correct _ _ _ _ _)

theorem disabled (x : Bits n) (hz : D.rows.tape.values x D.rows.z = false)
    (ho : D.rows.tape.values x D.rows.one = true) (off : D.rows.tape.values x (D.active u) = false) :
    (D.port u).table.values x (D.port u).active = false ∧
    (D.port u).table.values x (D.port u).negative = false := by
  have e := twoCash_ge g h a.d a.R k
  have hk := GapTape.finish_correct D.roots.tape (tap a g h D.rows.z) (tap a g h D.rows.one)
    (tap a g h (D.active u)) (tap a g h ∘ D.cols.request u) (tap a g h ∘ D.rows.request u)
    x ((D.keeps.use e x _).trans hz) ((D.keeps.use e x _).trans ho)
  exact ⟨(D.enabled u x).trans off,hk.2.trans (by
    have en : D.roots.tape.values x (tap a g h (D.active u)) = false :=
      (D.keeps.use e x _).trans off
    erw [en,Bool.false_and])⟩

noncomputable section
variable {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict a X Y) {x : Bits n} {t : Tag a.d} {i : X} {j : Option Y}

structure Input (x : Bits n) (t : Tag a.d) (i : X) (j : Option Y) : Prop where
  dataR : ∃ pos : X ↪ Fin (2^h), D.rows.Packed x pos S.rowLabel S.rowWord
  dataC : ∃ pos : Option Y ↪ Fin (2^h), D.cols.Packed x pos S.colLabel S.colWord
  rowLabel : D.cols.tape.values x ∘ D.cols.request u = S.rowLabel i
  colLabel : D.rows.tape.values x ∘ D.rows.request u = S.colLabel j
  slot : read D.rows.tape (D.addr u) x = Tag.number t
  active : D.rows.tape.values x (D.active u) = true
  linked : S.geom.linked t i j

variable {D S u} (w : D.Input u S x t i j)
include w

theorem Input.gap :
    (D.port u).table.values x (D.port u).negative = Tag.negative t ∧
    read (D.port u).table (D.port u).dist x = distance (S.x i) (S.geom.y j) := by
  obtain ⟨_,p⟩ := w.dataR
  let e := twoCash_ge g h a.d a.R k
  have hk := GapTape.finish_correct D.roots.tape (tap a g h D.rows.z) (tap a g h D.rows.one)
    (tap a g h (D.active u)) (tap a g h ∘ D.cols.request u) (tap a g h ∘ D.rows.request u)
    x ((D.keeps.use e x _).trans p.zero) ((D.keeps.use e x _).trans p.one)
  have r : D.roots.tape.values x ∘ (tap a g h ∘ D.cols.request u) =
      Rect.address a.d (some (S.x i)) := by
    refine Eq.trans (show _ = D.rows.tape.values x ∘ D.cols.request u from
      funext fun v => D.keeps.use e x _) ?_
    rw [D.same,w.rowLabel]; rfl
  have c : D.roots.tape.values x ∘ (tap a g h ∘ D.rows.request u) =
      Rect.address a.d (S.geom.y j) :=
    Eq.trans (funext fun v => D.keeps.use e x _) w.colLabel
  have low (v : Word (a.d+1) (n+limit a g h k)) (y : Option ℕ)
      (hv : D.roots.tape.values x ∘ v = Rect.address a.d y) (hy : y.getD 0 < 2^a.d) :
      read D.roots.tape (v ∘ Fin.castSucc) x = y.getD 0 := by
    change value ((D.roots.tape.values x ∘ v) ∘ Fin.castSucc) = _
    rw [hv,Rect.address,Rect.code_low,Digit.binary_value _ _ hy]
  have bit : D.roots.tape.values x ((tap a g h ∘ D.rows.request u) (Fin.last a.d)) =
      (S.geom.y j).isNone := by
    simpa [Rect.address,Rect.code] using congrFun c (Fin.last a.d)
  have act : D.roots.tape.values x (tap a g h (D.active u)) = true :=
    (D.keeps.use e x _).trans w.active
  obtain ⟨hd,hn⟩ := hk
  erw [low _ _ r (S.x_grid i),low _ _ c (S.column_grid j),bit] at hd
  erw [low _ _ r (S.x_grid i),low _ _ c (S.column_grid j),act,Bool.true_and] at hn
  refine ⟨hn.trans (GapTape.negative w.linked),hd.trans ?_⟩
  cases S.geom.y j <;> rfl

theorem Input.hit : (D.port u).Hit S x t i j := by
  obtain ⟨_,p⟩ := w.dataR
  obtain ⟨_,q⟩ := w.dataC
  have e := oneCash_ge g h a.d a.R k
  have cp := q.preserve e D.top.tape D.cols_kept
  have col : D.second.tape.values x ∘ D.second.request u = S.rowLabel i :=
    Eq.trans (funext fun j => D.cols_kept.use e x _) w.rowLabel
  have slot : read D.second.tape (afterAddr D.addr a.d a.R u) x = Tag.number t :=
    (D.first_keeps.read e x _).trans w.slot
  exact ⟨w.linked,(D.enabled u x).trans w.active,w.gap.1,
    (D.row_read u x).trans (S.row_root p w.colLabel w.slot),
    (D.col_read u x).trans (S.col_root cp col slot),w.gap.2⟩

end
end Rack
end Fourier.Fmm
