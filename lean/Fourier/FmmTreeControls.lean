import Fourier.FmmTwinBank

/-!
# Correct tree controls on the physical dictionary, for every digit

The request contains the actual opposite coordinate and descriptor
address. Both the descriptor and the active suffix of the prefix register
are quantum data. The result covers all padded descriptor addresses.
-/

namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior

namespace Tree.Lookup
variable {a : Plan} {n m k : ℕ} {Z : Type*} [Fintype Z]
    (q : Lookup a n m k) {T : Tree n m Z}

structure ValidAt (b : Table a T) (x : Bits n) : Prop where
  active : ∀ i, (q.table i).values x (q.enable i) = true
  first : ∀ i, read (q.table i) (q.left i) x = b.first i x
  total : ∀ i, read (q.table i) (q.parent i) x = b.total i x

end Tree.Lookup

namespace Rect.Bank
variable {a : Plan} {n k h g : ℕ} {Z : Type*} [Fintype Z]
  {B : Bank n k h a.d a.R} {x : Bits n} {i : Fin (2^h)}
  {addr : Fin (2^h) → Word g (n+k)} {side : Bool}
  {pos : Z ↪ Fin (2^h)} {mass : Z → ℕ} {tag : Z → Tag a.d}
  {T : Tree n (a.d+1) Z} {tab : Tree.Table a T} {slot : ℕ}
  (p : B.Packed x pos T.label mass)
  (keys : ∀ z t, key side t (T.label z) = key (!side) t (B.tape.values x ∘ B.request i) ↔
    tag z = t)
  (address : read B.tape (addr i) x = slot)
  (terms : ∀ z, tab.value x z = if Tag.number (tag z) = slot then mass z else 0)

include p keys address terms in
theorem Packed.node {r : ℕ} {y : Bits n}
    (words : B.tape.values x ∘ B.future i = y ∘ T.wire)
    (fit : (∑ z ∈ T.node r y, tab.value x z) < 2^a.R) :
    value (fun u => (B.run side r addr).bits x (i.val,u)) = ∑ z ∈ T.node r y, tab.value x z := by
  refine (p.read_at keys words addr address).trans ?_
  refine Eq.trans (congrArg (· % 2^a.R) ?_) (Nat.mod_eq_of_lt fit)
  rw [Tree.node,Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro z _
  have he : high r (T.label z) = high r (y ∘ T.wire) ↔ T.agrees r y z := high_eq _ _ _
  simp only [he,terms]
  split_ifs <;> grind

include p keys address terms in
theorem Packed.controls (word : B.tape.values x ∘ B.future i = x ∘ T.wire) :
    (B.controls side addr i).ValidAt tab x := by
  have hz (j : Fin (a.d+1)) :
      (B.second side addr j).tape.values x (lift (twoCash_ge g h a.d a.R k) B.z) = false :=
    ((B.both_keeps side addr j).use _ x _).trans p.zero
  constructor
  · intro j
    exact ((B.both_keeps side addr j).use (twoCash_ge _ _ _ _ _) x _).trans p.one
  · intro j
    simp only [Bank.controls]
    refine ((Operands.pad_read _ _ _ _ _ (hz j)).trans (B.child_read side addr j x i)).trans ?_
    let Q := (B.lane side addr (j.val+1)).tape
    let e := oneCash_ge g h a.d a.R k
    have keep : Keeps B.tape Q := B.lane_keeps _ _ _
    have p' : (B.leftBank j).Packed x pos T.label mass :=
      ⟨p.zero,p.one,p.source,p.weight,p.empty⟩
    have p'' : (B.after side addr j).Packed x pos T.label mass := p'.preserve e Q keep
    have k' : (B.after side addr j).tape.values x ∘ (B.after side addr j).request i =
        B.tape.values x ∘ B.request i := funext fun u => keep.use e x _
    have key' : ∀ z t, key side t (T.label z) =
        key (!side) t ((B.after side addr j).tape.values x ∘ (B.after side addr j).request i)
          ↔ tag z = t := by rw [k']; exact keys
    have a' : read Q (afterAddr addr a.d a.R i) x = slot := (keep.read e x _).trans address
    have w' : (B.after side addr j).tape.values x ∘ (B.after side addr j).future i =
        Function.update x (T.wire j) false ∘ T.wire := by
      refine Eq.trans (show _ = B.tape.values x ∘ (B.leftBank j).future i from
        funext fun u => keep.use e x _) ?_
      funext u
      by_cases eq : u = j
      · subst u
        simp [leftBank,p.zero]
      · simp only [Function.comp_apply,leftBank,Function.update_of_ne eq,
          Function.update_of_ne (T.wire.injective.ne eq)]
        exact congrFun word u
    exact p''.node key' a' terms w' (tab.fits j x).1
  · intro j
    simp only [Bank.controls]
    refine ((Operands.pad_read _ _ _ _ _ (hz j)).trans (B.parent_read side addr j x i)).trans ?_
    exact p.node keys address terms word (tab.fits j x).2

end Rect.Bank

noncomputable section
namespace Strict
variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  {n k h g : ℕ} {B : Rect.Bank n k h a.d a.R} {x : Bits n} {u : Fin (2^h)}
  {addr : Fin (2^h) → Word g (n+k)} {s : Fin a.J} (S : Strict a X Y)

theorem row_controls {pos : X ↪ Fin (2^h)} {j : Option Y}
    {q : Query a n (a.d+1) X (Option Y)} (lab : q.label = S.rowLabel)
    (p : B.Packed x pos S.rowLabel S.rowWord)
    (query : B.tape.values x ∘ B.request u = S.colLabel j)
    (future : B.tape.values x ∘ B.future u = x ∘ q.wire)
    (slot : read B.tape (addr u) x = s.val) (hit : q.key x = some (s,j)) :
    (B.controls true addr u).ValidAt (S.rowTable q) x := by
  have l : (S.rowTree q).label = S.rowLabel := lab
  have p' : B.Packed x pos (S.rowTree q).label S.rowWord := by rw [l]; exact p
  refine p'.controls (tag := fun i => S.geom.common i j) ?_ slot ?_ future
  · intro i t; rw [l,query]; exact S.row_match i j t
  · intro i
    have e : S.geom.location i j = s ↔ Tag.number (S.geom.common i j) = s.val := Fin.ext_iff
    simp only [rowTable,hit,e]

theorem col_controls {pos : Option Y ↪ Fin (2^h)} {i : X}
    {q : Query a n (a.d+1) (Option Y) X} (lab : q.label = S.colLabel)
    (p : B.Packed x pos S.colLabel S.colWord)
    (query : B.tape.values x ∘ B.request u = S.rowLabel i)
    (future : B.tape.values x ∘ B.future u = x ∘ q.wire)
    (slot : read B.tape (addr u) x = s.val) (hit : q.key x = some (s,i)) :
    (B.controls false addr u).ValidAt (S.colTable q) x := by
  have l : (S.colTree q).label = S.colLabel := lab
  have p' : B.Packed x pos (S.colTree q).label S.colWord := by rw [l]; exact p
  refine p'.controls (tag := fun j => S.geom.common i j) ?_ slot ?_ future
  · intro j t; rw [l,query]; exact S.col_match i j t
  · intro j
    have e : S.geom.location i j = s ↔ Tag.number (S.geom.common i j) = s.val := Fin.ext_iff
    simp only [colTable,hit,e]

end Strict
end
end Fourier.Fmm
