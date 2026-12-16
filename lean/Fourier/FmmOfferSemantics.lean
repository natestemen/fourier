import Fourier.FmmOfferLoader

/-!
# The complete transduction operands are lane-local

The shared dictionary is read coherently. Both physical table words
and the signed squared-distance calculation depend only on the two
coordinate words, descriptor and active flag in the addressed lane.
-/

namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic FiniteExterior Compare
open Rect.Bank

namespace Rect
variable {d h b m c g : ℕ}

def Dictionary.root (D : Dictionary h d) (b : ℕ) (side : Bool) (slot : ℕ)
    (query : Bits (d+1)) := D.get b side slot query (d+1) (fun _ => false)

theorem Bank.root_at (B : Bank m c h d b) (side : Bool)
    (addr : Fin (2^h) → Word g (m+c)) (x : Bits m)
    (hz : B.tape.values x B.z = false) (ho : B.tape.values x B.one = true) (i : Fin (2^h)) :
    value (fun u => (B.run side (d+1) addr).bits x (i.val,u)) =
      (B.dictionary x).root b side (read B.tape (addr i) x) (B.tape.values x ∘ B.request i) := by
  rw [B.at_level _ _ _ _ _ hz ho]
  have e : high (d+1) (B.tape.values x ∘ B.future i) = (fun _ => false) := by
    funext j
    exact if_neg j.isLt.not_ge
  rw [e]; rfl

theorem Bank.dictionary_kept (B : Bank m c h d b) (x : Bits m)
    {l : ℕ} (e : c ≤ l) (Q : Program m l) (keep : Keeps B.tape Q) :
    (B.inheritTape e Q).dictionary x = B.dictionary x :=
  congrArg₂ Dictionary.mk
    (funext fun u => funext fun v => keep.use e x (B.source u v))
    (funext fun u => keep.read e x (B.val u))

end Rect

namespace Offer
def Request.token {h : ℕ} (a : Plan) (r c : Rect.Dictionary h a.d) (u : Request a.d) :=
  form a u.row u.col u.enabled
    (r.root a.R true u.slot u.col) (c.root a.R false u.slot u.row)
end Offer

namespace Rack
variable {a : Plan} {m c k h g : ℕ} (D : Rack a m c h g)

def record (x : Bits m) (u : Fin (2^h)) : Offer.Request a.d :=
  ⟨D.rows.tape.values x ∘ D.cols.request u,D.rows.tape.values x ∘ D.rows.request u,
    read D.rows.tape (D.addr u) x,D.rows.tape.values x (D.active u)⟩

structure Seeded (x : Bits m) : Prop where
  zero : D.rows.tape.values x D.rows.z = false
  one : D.rows.tape.values x D.rows.one = true
  zero' : D.cols.tape.values x D.cols.z = false
  one' : D.cols.tape.values x D.cols.one = true

variable {D} {x : Bits m} (S : D.Seeded x) (i : Fin (2^h))
include S

theorem Seeded.row :
    read D.roots.tape (D.row i) x = (D.rows.dictionary x).root a.R true
      (read D.rows.tape (D.addr i) x) (D.rows.tape.values x ∘ D.rows.request i) := by
  refine Eq.trans ?_ (D.rows.root_at true D.addr x S.zero S.one i)
  refine Eq.trans ?_ (D.rows.lane_correct true D.addr (a.d+1) x i)
  exact congrArg value (funext fun j => D.second_keeps.use (oneCash_ge _ _ _ _ _) x _)

theorem Seeded.col :
    read D.roots.tape (D.col i) x = (D.cols.dictionary x).root a.R false
      (read D.rows.tape (D.addr i) x) (D.rows.tape.values x ∘ D.cols.request i) := by
  let e := oneCash_ge g h a.d a.R c
  have hz : D.second.tape.values x D.second.z = false := (D.cols_kept.use e x _).trans S.zero'
  have ho : D.second.tape.values x D.second.one = true := (D.cols_kept.use e x _).trans S.one'
  have t : D.second.dictionary x = D.cols.dictionary x :=
    D.cols.dictionary_kept x e D.top.tape D.cols_kept
  have u : read D.second.tape (afterAddr D.addr a.d a.R i) x = read D.rows.tape (D.addr i) x :=
    D.first_keeps.read e x _
  have q : D.second.tape.values x ∘ D.second.request i = D.rows.tape.values x ∘ D.cols.request i :=
    funext fun j => D.first_keeps.use e x _
  refine ((D.second.lane_correct false (afterAddr D.addr a.d a.R) (a.d+1) x i).trans
    (D.second.root_at false _ x hz ho i)).trans ?_
  rw [t,u,q]

theorem Seeded.token :
    (D.terms i).token x =
      (D.record x i).token a (D.rows.dictionary x) (D.cols.dictionary x) := by
  let e := twoCash_ge g h a.d a.R c
  have a' : D.roots.tape.values x ∘ (tap a g h ∘ D.cols.request i) =
      D.rows.tape.values x ∘ D.cols.request i := funext fun j => D.keeps.use e x _
  have b' : D.roots.tape.values x ∘ (tap a g h ∘ D.rows.request i) =
      D.rows.tape.values x ∘ D.rows.request i := funext fun j => D.keeps.use e x _
  have e' : D.roots.tape.values x (tap a g h (D.active i)) =
      D.rows.tape.values x (D.active i) := D.keeps.use e x _
  change Offer.form a (D.roots.tape.values x ∘ (tap a g h ∘ D.cols.request i))
    (D.roots.tape.values x ∘ (tap a g h ∘ D.rows.request i))
    (D.roots.tape.values x (tap a g h (D.active i)))
    (read D.roots.tape (D.row i) x) (read D.roots.tape (D.col i) x) = _
  rw [a',b',e',S.row,S.col]
  rfl

theorem Seeded.answer (ix : Fin k ↪ Fin (2^h)) (j : Fin k) :
    (D.loader ix).answer x j =
      ((D.record x (ix j)).token a (D.rows.dictionary x) (D.cols.dictionary x)).bits a :=
  (D.compute ix x S.zero S.one j).trans (congrArg (Offer.Token.bits a) (S.token _))

end Rack
end Fourier.Fmm
