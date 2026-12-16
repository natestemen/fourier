import Fourier.FmmTreeCircuit

/-!
# The two physical sampling trees from one strict residue table

A query is either a miss (including unused raw words) or a descriptor
slot and an occupied source. A padded or unmatched slot has an empty
tree automatically. The weight and packet identities hold on either
kind of slot, including the star.
-/

noncomputable section
namespace Fourier.Fmm
open FiniteExterior ExteriorAngles CliffordT

/-- The key is insensitive to every bit being prepared. -/
structure Query (a : Plan) (n m : ℕ) (Z I : Type*) where
  wire : Fin m ↪ Fin n
  label : Z ↪ Bits m
  key : Bits n → Option (Fin a.J × I)
  stable : ∀ x i b, key (Function.update x (wire i) b) = key x

namespace Strict
variable {a : Plan} {n m : ℕ} {X Y : Type*} [Fintype X] [Fintype Y]
  [DecidableEq X] [DecidableEq Y] (S : Strict a X Y)

def rowTree (q : Query a n m X (Option Y)) : Tree n m X where
  wire := q.wire
  label := q.label
  weight x := match q.key x with
    | none => fun _ => 0
    | some (l,j) => S.geom.row l j
  nonneg x i := by
    cases q.key x with
    | none => exact le_rfl
    | some y =>
      obtain ⟨l,j⟩ := y
      change 0 ≤ S.geom.row l j i
      rw [Geometry.row]; split
      · exact (S.a_pos i).le
      · exact le_rfl
  independent x i b := by rw [q.stable]

def colTree (q : Query a n m (Option Y) X) : Tree n m (Option Y) where
  wire := q.wire
  label := q.label
  weight x := match q.key x with
    | none => fun _ => 0
    | some (l,i) => S.geom.col l i
  nonneg x j := by
    cases q.key x with
    | none => exact le_rfl
    | some y =>
      obtain ⟨l,i⟩ := y
      change 0 ≤ S.geom.col l i j
      rw [Geometry.col]; split
      · exact (S.geom.posB j).le
      · exact le_rfl
  independent x i b := by rw [q.stable]

def rowTable (q : Query a n m X (Option Y)) : Tree.Table a (S.rowTree q) where
  value x i := match q.key x with
    | none => 0
    | some (l,j) => if S.geom.location i j = l then S.rowWord i else 0
  relative x i := by
    simp only [rowTree]
    cases q.key x with
    | none => simp [ExteriorAngles.Rel,decode]
    | some y =>
      obtain ⟨l,j⟩ := y
      simp only [Geometry.row]
      split
      · exact S.rowWord_spec i
      · simp [ExteriorAngles.Rel,decode]
  width x i := by
    split
    · positivity
    · split
      · exact mass_cap (S.rowWord_spec i) (S.row_range i).2
      · positivity
  capacity := S.cap

def colTable (q : Query a n m (Option Y) X) : Tree.Table a (S.colTree q) where
  value x j := match q.key x with
    | none => 0
    | some (l,i) => if S.geom.location i j = l then S.colWord j else 0
  relative x j := by
    simp only [colTree]
    cases q.key x with
    | none => simp [ExteriorAngles.Rel,decode]
    | some y =>
      obtain ⟨l,i⟩ := y
      simp only [Geometry.col]
      split
      · exact S.colWord_spec j
      · simp [ExteriorAngles.Rel,decode]
  width x j := by
    split
    · positivity
    · split
      · exact mass_cap (S.colWord_spec j) (S.col_range j).2
      · positivity
  capacity := by rw [Fintype.card_option,←S.card]; exact S.cap

theorem row_packet (q : Query a n m X (Option Y)) {x : Bits n} {l : Fin a.J} {j : Option Y}
    (hit : q.key x = some (l,j)) {i : X} (e : x ∘ q.wire = q.label i) :
    (S.rowTree q).amplitude 0 x =
      Packet.sample (S.geom.row l j) i + Packet.miss (S.geom.row l j)*(S.rowTree q).initial x := by
  rw [(S.rowTree q).finish x i e]
  simp only [rowTree,hit]

theorem col_packet (q : Query a n m (Option Y) X) {x : Bits n} {l : Fin a.J} {i : X}
    (hit : q.key x = some (l,i)) {j : Option Y} (e : x ∘ q.wire = q.label j) :
    (S.colTree q).amplitude 0 x =
      Packet.sample (S.geom.col l i) j + Packet.miss (S.geom.col l i)*(S.colTree q).initial x := by
  rw [(S.colTree q).finish x j e]
  simp only [colTree,hit]

theorem row_miss (q : Query a n m X (Option Y)) {x : Bits n} (off : q.key x = none) :
    (S.rowTree q).amplitude 0 x = (S.rowTree q).initial x := by
  rw [Tree.amplitude,Tree.root]
  simp [rowTree,off,Packet.mass]

theorem col_miss (q : Query a n m (Option Y) X) {x : Bits n} (off : q.key x = none) :
    (S.colTree q).amplitude 0 x = (S.colTree q).initial x := by
  rw [Tree.amplitude,Tree.root]
  simp [colTree,off,Packet.mass]

end Strict
end Fourier.Fmm
